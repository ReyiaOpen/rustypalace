//! Palaces in Milvus Lite, the form of Milvus that keeps everything in a folder. New rows go to a
//! log in Arrow's format, and later to Parquet files. Nothing is changed in place: a write adds a
//! row with a higher number, and a delete is a row in a file of its own.

use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, UInt64Type};
use arrow_array::{Array, RecordBatch};
use arrow_ipc::reader::StreamReader;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::Value;

use super::remote::slug;
use super::{Out, Record};

pub struct Lite {
    /// The folder with one folder for each collection.
    pub collections: PathBuf,
    /// What their names start with, when the palace has a namespace.
    pub prefix: String,
}

type Batches = Box<dyn Iterator<Item = Result<RecordBatch>>>;

/// Reads a Parquet file, or a log up to where it was cut off.
fn batches(path: &Path, columns: Option<&[&str]>) -> Result<Batches> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    if path.extension().is_some_and(|e| e == "arrow") {
        // Milvus Lite does not finish a log it is still writing, and reads what is whole.
        let Ok(log) = StreamReader::try_new(BufReader::new(file), None) else {
            return Ok(Box::new(std::iter::empty()));
        };
        return Ok(Box::new(log.map_while(Result::ok).map(Ok)));
    }
    let mut reader = ParquetRecordBatchReaderBuilder::try_new(file)?.with_batch_size(256);
    if let Some(columns) = columns {
        let mask = ProjectionMask::columns(reader.parquet_schema(), columns.iter().copied());
        reader = reader.with_projection(mask);
    }
    Ok(Box::new(reader.build()?.map(|batch| Ok(batch?))))
}

fn column<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a dyn Array> {
    let found = batch.column_by_name(name).with_context(|| format!("there is no column {name}"))?;
    Ok(found.as_ref())
}

fn text(array: &dyn Array, row: usize) -> Result<&str> {
    if array.is_null(row) {
        return Ok("");
    }
    if let Some(strings) = array.as_string_opt::<i32>() {
        return Ok(strings.value(row));
    }
    let strings = array.as_string_opt::<i64>().context("a column does not hold text")?;
    Ok(strings.value(row))
}

fn number(array: &dyn Array, row: usize) -> Result<u64> {
    let numbers = array.as_primitive_opt::<UInt64Type>();
    Ok(numbers.context("a column does not hold whole numbers")?.value(row))
}

fn vector(array: &dyn Array, row: usize) -> Option<Vec<f32>> {
    if array.is_null(row) {
        return None;
    }
    let one = match (array.as_fixed_size_list_opt(), array.as_list_opt::<i32>()) {
        (Some(list), _) => list.value(row),
        (None, Some(list)) => list.value(row),
        (None, None) => return None,
    };
    Some(one.as_primitive_opt::<Float32Type>()?.values().to_vec())
}

/// The highest number of each id in some files.
fn newest(files: &[PathBuf]) -> Result<HashMap<String, u64>> {
    let mut newest = HashMap::new();
    for file in files {
        for batch in batches(file, Some(&["id", "_seq"]))? {
            let batch = batch?;
            let (ids, numbers) = (column(&batch, "id")?, column(&batch, "_seq")?);
            for row in 0..batch.num_rows() {
                let (id, number) = (text(ids, row)?, number(numbers, row)?);
                match newest.get_mut(id) {
                    Some(last) if *last >= number => {}
                    Some(last) => *last = number,
                    None => drop(newest.insert(id.to_owned(), number)),
                }
            }
        }
    }
    Ok(newest)
}

impl Lite {
    fn folder(&self, collection: &str) -> PathBuf {
        self.collections.join(format!("{}{}", self.prefix, slug(collection, false, 120)))
    }

    pub fn has(&self, collection: &str) -> bool {
        self.folder(collection).join("schema.json").is_file()
    }

    pub fn read(&self, collection: &str, out: &mut Out) -> Result<()> {
        let folder = self.folder(collection);
        let (mut rows, mut deletes) = (Vec::new(), Vec::new());
        let log = folder.join("wal");
        if log.is_dir() {
            for file in std::fs::read_dir(log)? {
                let file = file?.path();
                match file.file_name().and_then(|n| n.to_str()) {
                    Some(name) if !name.ends_with(".arrow") => {}
                    Some(name) if name.starts_with("wal_data_") => rows.push(file),
                    Some(name) if name.starts_with("wal_delta_") => deletes.push(file),
                    _ => {}
                }
            }
        }
        let manifest = folder.join("manifest.json");
        if manifest.is_file() {
            let manifest: Value = serde_json::from_slice(&std::fs::read(&manifest)?)?;
            let version = &manifest["manifest_format_version"];
            ensure!(
                version.as_i64().is_none_or(|v| v <= 2),
                "Milvus Lite's format {version} is new"
            );
            for (partition, files) in manifest["partitions"].as_object().into_iter().flatten() {
                for (kind, list) in [("data_files", &mut rows), ("delta_files", &mut deletes)] {
                    for file in files[kind].as_array().into_iter().flatten() {
                        let file = file.as_str().unwrap_or_default().replace('\\', "/");
                        if file.split('/').any(|part| part == "..") || file.starts_with('/') {
                            bail!("the manifest names a file outside the palace");
                        }
                        list.push(folder.join("partitions").join(partition).join(file));
                    }
                }
            }
        }
        let (mut newest_row, deleted) = (newest(&rows)?, newest(&deletes)?);
        newest_row.retain(|id, number| deleted.get(id).is_none_or(|at| at <= number));
        for file in &rows {
            for batch in batches(file, None)? {
                let batch = batch?;
                let get = |name| column(&batch, name);
                let (ids, numbers) = (get("id")?, get("_seq")?);
                let (documents, metadata) = (get("document")?, get("metadata")?);
                let vectors = get("vector")?;
                for row in 0..batch.num_rows() {
                    let id = text(ids, row)?;
                    // A row that is both in the log and in a file is taken once.
                    if newest_row.get(id) != Some(&number(numbers, row)?) {
                        continue;
                    }
                    newest_row.remove(id);
                    let meta = text(metadata, row)?;
                    let meta = serde_json::from_str(if meta.is_empty() { "{}" } else { meta });
                    out.push(Record {
                        id: id.to_owned(),
                        document: text(documents, row)?.to_owned(),
                        metadata: meta.with_context(|| format!("{id} has damaged metadata"))?,
                        vector: vector(vectors, row),
                    })?;
                }
            }
        }
        ensure!(newest_row.is_empty(), "{} rows are missing from their files", newest_row.len());
        Ok(())
    }
}
