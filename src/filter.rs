//! Translates metadata filters to SQL.
//!
//! The operators are the ones Python MemPalace takes. Every one of them runs in PostgreSQL, so a
//! filter never makes the client read the whole table.

use anyhow::{Result, bail};
use serde_json::{Value, json};
use tokio_postgres::types::ToSql;

use crate::text::encode_operand;

pub type Param = Box<dyn ToSql + Sync + Send>;

/// SQL parameters collected while a statement is built.
#[derive(Default)]
pub struct Params(pub Vec<Param>);

impl Params {
    pub fn push(&mut self, value: impl ToSql + Sync + Send + 'static) -> String {
        self.0.push(Box::new(value));
        format!("${}", self.0.len())
    }

    pub fn refs(&self) -> Vec<&(dyn ToSql + Sync)> {
        self.0.iter().map(|p| p.as_ref() as &(dyn ToSql + Sync)).collect()
    }
}

fn join(parts: Vec<String>, op: &str, empty: &str) -> String {
    if parts.is_empty() { empty.to_owned() } else { format!("({})", parts.join(op)) }
}

fn equals(field: &str, value: &Value, params: &mut Params) -> String {
    // Containment can use a GIN index on `metadata`. It is broader than equality for arrays and
    // objects, so those also compare the value itself.
    let value = encode_operand(value);
    let contains = params.push(json!({ field: value }));
    if value.is_array() || value.is_object() {
        let (f, v) = (params.push(field.to_owned()), params.push(value));
        return format!("(metadata @> {contains} AND metadata->{f}::text = {v})");
    }
    format!("metadata @> {contains}")
}

fn one_of(field: &str, value: &Value, params: &mut Params) -> Result<String> {
    let Some(items) = value.as_array() else {
        bail!("$in and $nin take a list");
    };
    let parts = items.iter().map(|v| equals(field, v, params)).collect();
    Ok(join(parts, " OR ", "FALSE"))
}

fn operator(field: &str, op: &str, value: &Value, params: &mut Params) -> Result<String> {
    Ok(match op {
        "$eq" => equals(field, value, params),
        "$ne" => format!("NOT {}", equals(field, value, params)),
        "$in" => one_of(field, value, params)?,
        "$nin" => format!("NOT {}", one_of(field, value, params)?),
        "$gt" | "$gte" | "$lt" | "$lte" => {
            let symbol = match op {
                "$gt" => ">",
                "$gte" => ">=",
                "$lt" => "<",
                _ => "<=",
            };
            let kind = match value {
                Value::Number(_) => "number",
                Value::String(_) => "string",
                _ => bail!("{op} takes a number or a string"),
            };
            let f = params.push(field.to_owned());
            if let Some(number) = value.as_f64() {
                let v = params.push(number);
                // CASE keeps the cast away from rows whose value is not a number.
                format!(
                    "(CASE WHEN jsonb_typeof(metadata->{f}::text) = '{kind}' \
                     THEN (metadata->>{f}::text)::float8 {symbol} {v} ELSE FALSE END)"
                )
            } else {
                let encoded = encode_operand(value);
                let v = params.push(encoded.as_str().unwrap_or_default().to_owned());
                format!(
                    "(jsonb_typeof(metadata->{f}::text) = '{kind}' \
                     AND (metadata->>{f}::text) COLLATE \"C\" {symbol} {v})"
                )
            }
        }
        "$exists" => {
            let Some(wanted) = value.as_bool() else { bail!("$exists takes true or false") };
            let f = params.push(field.to_owned());
            format!("(metadata->{f}::text IS NOT NULL) = {}", if wanted { "TRUE" } else { "FALSE" })
        }
        "$contains" => {
            let Some(text) = value.as_str() else { bail!("$contains takes a string") };
            let (f, v) = (params.push(field.to_owned()), params.push(text.to_owned()));
            format!("COALESCE(strpos(metadata->>{f}::text, {v}) > 0, FALSE)")
        }
        _ => bail!("unsupported filter operator {op:?}"),
    })
}

/// Returns a boolean SQL expression for `filter`, appending its values to `params`.
pub fn to_sql(filter: &Value, params: &mut Params) -> Result<String> {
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
                let inner = items.iter().map(|f| to_sql(f, params)).collect::<Result<_>>()?;
                parts.push(join(inner, if key == "$and" { " AND " } else { " OR " }, "TRUE"));
            }
            k if k.starts_with('$') => bail!("unsupported filter operator {k:?}"),
            field => match value.as_object() {
                Some(ops) if ops.keys().any(|k| k.starts_with('$')) => {
                    for (op, operand) in ops {
                        parts.push(operator(field, op, operand, params)?);
                    }
                }
                _ => parts.push(equals(field, value, params)),
            },
        }
    }
    Ok(join(parts, " AND ", "TRUE"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_never_reach_the_sql_text() {
        let mut p = Params::default();
        let filter = json!({"wing\"'": "x'; DROP TABLE t; --", "n": {"$gt": 3}});
        let sql = to_sql(&filter, &mut p).unwrap();
        assert!(!sql.contains("DROP") && !sql.contains("wing"));
        assert_eq!(p.0.len(), 3);
    }

    #[test]
    fn unknown_operators_are_refused() {
        assert!(to_sql(&json!({"a": {"$regex": "x"}}), &mut Params::default()).is_err());
        assert!(to_sql(&json!({"$not": []}), &mut Params::default()).is_err());
    }
}
