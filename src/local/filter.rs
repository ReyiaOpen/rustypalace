//! Translates metadata filters to SQL for Chroma's tables, where each metadata value is a row.

use anyhow::{Result, bail};
use rusqlite::types::Value as Sql;
use serde_json::Value;

/// How a condition is looked up.
#[derive(Clone, Copy, PartialEq)]
pub enum Plan {
    /// First finds all rows with the value. For lists and counts.
    Find,
    /// Finds the rows with the texts of the filter, and looks at each of their drawers for the
    /// rest. For a filter with `leads`, next to which the rest can hold for millions.
    Lead,
    /// Looks at one drawer at a time. For checking a few drawers.
    Check,
}

/// SQL parameters collected while a statement is built.
#[derive(Default)]
pub struct Params(pub Vec<Sql>);

impl Params {
    pub fn push(&mut self, value: impl Into<Sql>) -> String {
        self.0.push(value.into());
        format!("?{}", self.0.len())
    }

    pub fn strings(&mut self, values: &[String]) -> String {
        self.push(serde_json::to_string(values).unwrap_or_default())
    }

    pub fn refs(&self) -> impl rusqlite::Params + '_ {
        rusqlite::params_from_iter(self.0.iter())
    }
}

/// A condition on the rows of metadata of drawer `e`.
fn holds(plan: Plan, conditions: &[String]) -> String {
    match plan {
        // Chroma has an index for each kind of value but this one.
        Plan::Find | Plan::Lead if !conditions.iter().any(|c| c.contains("bool_value")) => {
            let rows: Vec<String> = conditions
                .iter()
                .map(|c| format!("SELECT m.id FROM embedding_metadata m WHERE {c}"))
                .collect();
            format!("e.id IN ({})", rows.join(" UNION ALL "))
        }
        _ => format!(
            "EXISTS (SELECT 1 FROM embedding_metadata m WHERE m.id = e.id AND ({}))",
            conditions.join(" OR ")
        ),
    }
}

/// The conditions under which `field` has one of `values`.
fn equal(field: &str, values: &[Value], params: &mut Params) -> Result<Vec<String>> {
    let f = params.push(field.to_owned());
    let (mut words, mut out) = (Vec::new(), Vec::new());
    for value in values {
        match value {
            Value::String(s) => words.push(s.clone()),
            Value::Number(n) => {
                let n = match n.as_i64() {
                    Some(whole) => params.push(whole),
                    None => params.push(n.as_f64().unwrap_or(f64::NAN)),
                };
                out.push(format!("m.key = {f} AND m.int_value = {n}"));
                out.push(format!("m.key = {f} AND m.float_value = {n}"));
            }
            Value::Bool(b) => {
                out.push(format!("m.key = {f} AND m.bool_value = {}", i64::from(*b)));
            }
            Value::Null => {} // Chroma has no such value.
            _ => bail!("a palace in Chroma cannot be filtered by a list or an object"),
        }
    }
    match words.as_slice() {
        [] => {}
        [one] => out.push(format!("m.key = {f} AND m.string_value = {}", params.push(one.clone()))),
        many => {
            let list = params.strings(many);
            out.push(format!(
                "m.key = {f} AND m.string_value IN (SELECT value FROM json_each({list}))"
            ));
        }
    }
    if out.is_empty() {
        out.push("FALSE".into());
    }
    Ok(out)
}

fn operator(
    field: &str,
    op: &str,
    value: &Value,
    plan: Plan,
    params: &mut Params,
) -> Result<String> {
    let texts = match value {
        Value::Array(list) => list.iter().all(Value::is_string),
        one => one.is_string(),
    };
    let plan = match plan {
        Plan::Lead if !(texts && ["$eq", "$in"].contains(&op)) => Plan::Check,
        plan => plan,
    };
    let one = std::slice::from_ref(value);
    let listed = || value.as_array().ok_or_else(|| anyhow::anyhow!("$in and $nin take a list"));
    Ok(match op {
        "$eq" => holds(plan, &equal(field, one, params)?),
        "$ne" => format!("NOT {}", holds(plan, &equal(field, one, params)?)),
        "$in" => holds(plan, &equal(field, listed()?, params)?),
        "$nin" => format!("NOT {}", holds(plan, &equal(field, listed()?, params)?)),
        "$gt" | "$gte" | "$lt" | "$lte" => {
            let symbol = match op {
                "$gt" => ">",
                "$gte" => ">=",
                "$lt" => "<",
                _ => "<=",
            };
            let f = params.push(field.to_owned());
            let columns: &[&str] = match value {
                Value::Number(_) => &["int_value", "float_value"],
                Value::String(_) => &["string_value"],
                _ => bail!("{op} takes a number or a string"),
            };
            let v = match value {
                Value::String(s) => params.push(s.clone()),
                number => params.push(number.as_f64().unwrap_or(f64::NAN)),
            };
            let conditions: Vec<String> =
                columns.iter().map(|c| format!("m.key = {f} AND m.{c} {symbol} {v}")).collect();
            holds(plan, &conditions)
        }
        "$exists" => {
            let Some(wanted) = value.as_bool() else { bail!("$exists takes true or false") };
            let f = params.push(field.to_owned());
            // These two are always text, for which there is an index.
            let found = match ["parent_drawer_id", "parent_entry_id"].contains(&field) {
                true => holds(plan, &[format!("m.key = {f} AND m.string_value IS NOT NULL")]),
                false => holds(Plan::Check, &[format!("m.key = {f}")]),
            };
            format!("({found}) = {}", if wanted { "TRUE" } else { "FALSE" })
        }
        "$contains" => {
            let Some(text) = value.as_str() else { bail!("$contains takes a string") };
            let (f, v) = (params.push(field.to_owned()), params.push(text.to_owned()));
            holds(
                plan,
                &[format!(
                    "m.key = {f} AND m.string_value IS NOT NULL AND instr(m.string_value, {v}) > 0"
                )],
            )
        }
        _ => bail!("unsupported filter operator {op:?}"),
    })
}

/// Names of metadata with texts.
pub type Lead<'a> = Vec<(&'a str, &'a str)>;

/// The names and texts of which a drawer under `filter` has at least one, such as its file or its
/// wing. One list for each condition that has to hold, as far as it can be told this way.
pub fn leads(filter: &Value) -> Vec<Lead<'_>> {
    let mut out = Vec::new();
    for (key, value) in filter.as_object().into_iter().flatten() {
        let items = || value.as_array().into_iter().flatten();
        let any = match key.as_str() {
            "$and" => {
                out.extend(items().flat_map(leads));
                None
            }
            // One lead of each branch.
            "$or" => items()
                .map(|branch| leads(branch).into_iter().next())
                .collect::<Option<Vec<_>>>()
                .map(|branches| branches.concat()),
            field => match (value.get("$eq").unwrap_or(value), value.get("$in")) {
                (Value::String(text), _) => Some(vec![(field, text.as_str())]),
                (_, Some(Value::Array(texts))) => {
                    texts.iter().map(|text| Some((field, text.as_str()?))).collect()
                }
                _ => None,
            },
        };
        out.extend(any);
    }
    out
}

/// Returns a boolean SQL expression about drawer `e` for `filter`.
pub fn to_sql(filter: &Value, plan: Plan, params: &mut Params) -> Result<String> {
    let Some(object) = filter.as_object() else {
        bail!("a filter must be an object");
    };
    let mut parts = Vec::new();
    for (key, value) in object {
        match key.as_str() {
            "$and" | "$or" => {
                let Some(items) = value.as_array().filter(|a| !a.is_empty()) else {
                    bail!("{key} takes a non-empty list");
                };
                let inner: Vec<String> =
                    items.iter().map(|f| to_sql(f, plan, params)).collect::<Result<_>>()?;
                let op = if key == "$and" { " AND " } else { " OR " };
                parts.push(format!("({})", inner.join(op)));
            }
            k if k.starts_with('$') => bail!("unsupported filter operator {k:?}"),
            field => match value.as_object() {
                Some(ops) if ops.keys().any(|k| k.starts_with('$')) => {
                    for (op, operand) in ops {
                        parts.push(operator(field, op, operand, plan, params)?);
                    }
                }
                _ => parts.push(operator(field, "$eq", value, plan, params)?),
            },
        }
    }
    Ok(if parts.is_empty() { "TRUE".into() } else { format!("({})", parts.join(" AND ")) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_filter_leads_to_its_drawers() {
        let all = |filter: Value| {
            let owned = |(a, b): (&str, &str)| format!("{a}={b}");
            let lists = leads(&filter).into_iter();
            lists.map(|any| any.into_iter().map(owned).collect::<Vec<_>>()).collect::<Vec<_>>()
        };
        assert_eq!(all(json!({"wing": "a", "n": 1})), [["wing=a"]]);
        let filter = json!({"$and": [{"wing": {"$in": ["a", "b"]}}, {"room": {"$eq": "c"}}]});
        assert_eq!(all(filter), [vec!["wing=a", "wing=b"], vec!["room=c"]]);
        assert_eq!(all(json!({"$or": [{"a": "x"}, {"b": "y"}]})), [["a=x", "b=y"]]);
        for none in [
            json!({"$or": [{"a": "x"}, {"n": 0}]}),
            json!({"a": {"$ne": "x"}}),
            json!({"a": {"$in": ["x", 1]}}),
            json!({"a": {"$exists": true}}),
            json!({}),
        ] {
            assert!(leads(&none).is_empty(), "{none}");
        }
    }
}
