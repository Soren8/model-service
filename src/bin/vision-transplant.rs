//! Replaces the EXL3-quantized `model.visual.*` tensors of a sharded safetensors
//! checkpoint with the unquantized BF16 `vision_tower.*` tensors of a stock MLX
//! checkpoint, so engines that cannot load a quantized vision tower can run it.
//!
//! Usage: `vision-transplant SRC_DIR STOCK_DIR DST_DIR`

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Map, Value, json};

const VISUAL: &str = "model.visual.";
const STOCK_PREFIX: &str = "vision_tower.";
const INDEX: &str = "model.safetensors.index.json";
const METADATA: &str = "__metadata__";
const COPY_BUF: usize = 16 << 20;
const MAX_HEADER: u64 = 100 << 20;

struct Header {
    data_start: u64,
    entries: Map<String, Value>,
}

#[derive(Clone)]
struct TensorInfo {
    dtype: String,
    shape: Vec<u64>,
    begin: u64,
    end: u64,
}

impl TensorInfo {
    fn len(&self) -> u64 {
        self.end - self.begin
    }
}

struct StockTensor {
    file: PathBuf,
    data_start: u64,
    info: TensorInfo,
}

fn read_header(path: &Path) -> Result<Header> {
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let file_len = f.metadata()?.len();
    let mut len = [0u8; 8];
    f.read_exact(&mut len)
        .with_context(|| format!("{}: read header length", path.display()))?;
    let n = u64::from_le_bytes(len);
    ensure!(n <= MAX_HEADER, "{}: header length {n} too large", path.display());
    let data_start = 8 + n;
    ensure!(
        data_start <= file_len,
        "{}: header length {n} exceeds file size {file_len}",
        path.display()
    );
    let mut raw = vec![0u8; usize::try_from(n)?];
    f.read_exact(&mut raw)?;
    let entries = match serde_json::from_slice(&raw)
        .with_context(|| format!("{}: parse header", path.display()))?
    {
        Value::Object(m) => m,
        _ => bail!("{}: header is not a JSON object", path.display()),
    };
    let header = Header { data_start, entries };
    let data_len = file_len - data_start;
    for name in header.entries.keys().filter(|k| *k != METADATA) {
        let t = header.tensor(path, name)?;
        ensure!(
            t.end <= data_len,
            "{}: tensor {name} ends at {} beyond data length {data_len}",
            path.display(),
            t.end
        );
    }
    Ok(header)
}

impl Header {
    fn tensor(&self, path: &Path, name: &str) -> Result<TensorInfo> {
        let ctx = || format!("{}: tensor {name}", path.display());
        let v = self.entries.get(name).with_context(|| format!("{}: missing", ctx()))?;
        let dtype = v["dtype"]
            .as_str()
            .with_context(|| format!("{}: malformed dtype", ctx()))?
            .to_string();
        let shape = v["shape"]
            .as_array()
            .and_then(|a| a.iter().map(Value::as_u64).collect::<Option<Vec<_>>>())
            .with_context(|| format!("{}: malformed shape", ctx()))?;
        let offsets = v["data_offsets"]
            .as_array()
            .and_then(|a| a.iter().map(Value::as_u64).collect::<Option<Vec<_>>>())
            .with_context(|| format!("{}: malformed data_offsets", ctx()))?;
        let [begin, end] = offsets[..] else {
            bail!("{}: data_offsets must have two entries", ctx());
        };
        ensure!(begin <= end, "{}: data_offsets [{begin}, {end}] reversed", ctx());
        Ok(TensorInfo {
            dtype,
            shape,
            begin,
            end,
        })
    }

    fn has_visual(&self) -> bool {
        self.entries.keys().any(|k| k.starts_with(VISUAL))
    }
}

fn copy_range(src: &mut File, offset: u64, len: u64, out: &mut File, buf: &mut [u8]) -> Result<()> {
    src.seek(SeekFrom::Start(offset))?;
    let mut left = len;
    while left > 0 {
        let chunk = usize::try_from(left.min(buf.len() as u64))?;
        src.read_exact(&mut buf[..chunk])?;
        out.write_all(&buf[..chunk])?;
        left -= chunk as u64;
    }
    Ok(())
}

fn element_count(shape: &[u64]) -> Result<u64> {
    shape
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .context("shape element count overflows")
}

fn channel_first_shape(shape: &[u64]) -> Vec<u64> {
    match *shape {
        [o, d, h, w, c] => vec![o, c, d, h, w],
        _ => shape.to_vec(),
    }
}

fn permute_channel_first(data: &[u8], shape: &[u64]) -> Result<Vec<u8>> {
    let [o_n, d_n, h_n, w_n, c_n] = shape
        .iter()
        .map(|&d| usize::try_from(d))
        .collect::<Result<Vec<_>, _>>()?[..]
    else {
        bail!("expected a 5-D shape, got {shape:?}");
    };
    let mut out = vec![0u8; data.len()];
    let mut src = 0;
    for o in 0..o_n {
        for d in 0..d_n {
            for h in 0..h_n {
                for w in 0..w_n {
                    for c in 0..c_n {
                        let dst = (((o * c_n + c) * d_n + d) * h_n + h) * w_n + w;
                        out[2 * dst..2 * dst + 2].copy_from_slice(&data[2 * src..2 * src + 2]);
                        src += 1;
                    }
                }
            }
        }
    }
    Ok(out)
}

fn load_stock(dir: &Path) -> Result<BTreeMap<String, StockTensor>> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .with_context(|| format!("read {}", dir.display()))?
        .map(|e| e.map(|e| e.path()))
        .collect::<std::io::Result<_>>()?;
    files.retain(|p| p.extension().is_some_and(|e| e == "safetensors"));
    files.sort();
    let mut stock = BTreeMap::new();
    for file in files {
        let header = read_header(&file)?;
        for name in header.entries.keys() {
            let Some(rest) = name.strip_prefix(STOCK_PREFIX) else {
                continue;
            };
            let info = header.tensor(&file, name)?;
            ensure!(
                info.dtype == "BF16",
                "{}: stock tensor {name} has dtype {}, expected BF16",
                file.display(),
                info.dtype
            );
            let expected = element_count(&info.shape)?
                .checked_mul(2)
                .context("tensor byte length overflows")?;
            ensure!(
                info.len() == expected,
                "{}: stock tensor {name} has {} bytes, shape {:?} needs {expected}",
                file.display(),
                info.len(),
                info.shape
            );
            let key = format!("{VISUAL}{rest}");
            let prev = stock.insert(
                key.clone(),
                StockTensor {
                    file: file.clone(),
                    data_start: header.data_start,
                    info,
                },
            );
            ensure!(prev.is_none(), "{key} appears in more than one stock file");
        }
    }
    ensure!(
        !stock.is_empty(),
        "no {STOCK_PREFIX}* tensors found in {}",
        dir.display()
    );
    Ok(stock)
}

fn replace_entry(path: &Path) -> Result<()> {
    if fs::symlink_metadata(path).is_ok() {
        fs::remove_file(path).with_context(|| format!("remove {}", path.display()))?;
    }
    Ok(())
}

fn serialize_header(entries: &[(String, Value)]) -> Result<Vec<u8>> {
    let mut raw = b"{".to_vec();
    for (i, (k, v)) in entries.iter().enumerate() {
        if i > 0 {
            raw.push(b',');
        }
        serde_json::to_writer(&mut raw, k)?;
        raw.push(b':');
        serde_json::to_writer(&mut raw, v)?;
    }
    raw.push(b'}');
    raw.resize(raw.len().next_multiple_of(8), b' ');
    Ok(raw)
}

fn rewrite_shard(
    src: &Path,
    header: &Header,
    stock: &BTreeMap<String, StockTensor>,
    dst: &Path,
) -> Result<(usize, usize)> {
    let mut keep = Vec::new();
    for name in header.entries.keys() {
        if name != METADATA && !name.starts_with(VISUAL) {
            keep.push((name.clone(), header.tensor(src, name)?));
        }
    }
    keep.sort_by(|a, b| (a.1.begin, &a.0).cmp(&(b.1.begin, &b.0)));

    let mut entries = Vec::new();
    if let Some(m) = header.entries.get(METADATA) {
        entries.push((METADATA.to_string(), m.clone()));
    }
    let mut off = 0u64;
    let mut advance = |len: u64| -> Result<[u64; 2]> {
        let end = off.checked_add(len).context("data offset overflows")?;
        let range = [off, end];
        off = end;
        Ok(range)
    };
    for (name, info) in &keep {
        let mut v = header.entries[name].clone();
        v["data_offsets"] = json!(advance(info.len())?);
        entries.push((name.clone(), v));
    }
    for (name, t) in stock {
        let v = json!({
            "dtype": "BF16",
            "shape": channel_first_shape(&t.info.shape),
            "data_offsets": advance(t.info.len())?,
        });
        entries.push((name.clone(), v));
    }
    let raw = serialize_header(&entries)?;

    let mut input = File::open(src).with_context(|| format!("open {}", src.display()))?;
    let mut out = File::create(dst).with_context(|| format!("create {}", dst.display()))?;
    let mut buf = vec![0u8; COPY_BUF];
    out.write_all(&(raw.len() as u64).to_le_bytes())?;
    out.write_all(&raw)?;
    for (name, info) in &keep {
        let start = header.data_start.checked_add(info.begin).context("offset overflows")?;
        copy_range(&mut input, start, info.len(), &mut out, &mut buf)
            .with_context(|| format!("copy {name} from {}", src.display()))?;
    }
    for (name, t) in stock {
        let mut f = File::open(&t.file).with_context(|| format!("open {}", t.file.display()))?;
        let start = t.data_start.checked_add(t.info.begin).context("offset overflows")?;
        if t.info.shape.len() == 5 {
            f.seek(SeekFrom::Start(start))?;
            let mut data = vec![0u8; usize::try_from(t.info.len())?];
            f.read_exact(&mut data)
                .with_context(|| format!("read {name} from {}", t.file.display()))?;
            out.write_all(&permute_channel_first(&data, &t.info.shape)?)?;
        } else {
            copy_range(&mut f, start, t.info.len(), &mut out, &mut buf)
                .with_context(|| format!("copy {name} from {}", t.file.display()))?;
        }
    }
    out.sync_all()?;
    Ok((keep.len(), stock.len()))
}

fn is_shard(name: &str) -> bool {
    name.starts_with("model-") && name.ends_with(".safetensors")
}

fn run(src: &Path, stock_dir: &Path, dst: &Path) -> Result<()> {
    let stock = load_stock(stock_dir)?;
    fs::create_dir_all(dst).with_context(|| format!("create {}", dst.display()))?;
    ensure!(
        src.canonicalize()? != dst.canonicalize()?,
        "SRC_DIR and DST_DIR must differ"
    );

    let mut names = Vec::new();
    for entry in fs::read_dir(src).with_context(|| format!("read {}", src.display()))? {
        let name = entry?.file_name();
        let name = name
            .to_str()
            .with_context(|| format!("non-UTF-8 file name {name:?} in {}", src.display()))?
            .to_string();
        names.push(name);
    }
    names.sort();
    ensure!(
        names.iter().any(|n| n == INDEX),
        "{INDEX} not found in {}",
        src.display()
    );

    let mut visual_shard = None;
    for name in names.iter().filter(|n| is_shard(n)) {
        let header = read_header(&src.join(name))?;
        if header.has_visual() {
            if let Some((prev, _)) = &visual_shard {
                bail!("{VISUAL}* tensors found in both {prev} and {name}; expected one shard");
            }
            visual_shard = Some((name.clone(), header));
        }
    }
    let (changed, header) =
        visual_shard.with_context(|| format!("no shard in {} contains {VISUAL}*", src.display()))?;

    for name in &names {
        let (s, d) = (src.join(name), dst.join(name));
        if *name == INDEX {
            continue;
        }
        replace_entry(&d)?;
        if *name == changed {
            let (kept, written) = rewrite_shard(&s, &header, &stock, &d)?;
            println!("{name}: kept {kept} tensors, wrote {written} vision tensors");
        } else {
            symlink(s.canonicalize()?, &d).with_context(|| format!("symlink {}", d.display()))?;
        }
    }

    let index_src = src.join(INDEX);
    let mut index: Value = serde_json::from_slice(
        &fs::read(&index_src).with_context(|| format!("read {}", index_src.display()))?,
    )
    .with_context(|| format!("parse {}", index_src.display()))?;
    let wm = index
        .get_mut("weight_map")
        .and_then(Value::as_object_mut)
        .with_context(|| format!("{}: missing weight_map object", index_src.display()))?;
    wm.retain(|k, _| !k.starts_with(VISUAL));
    for k in stock.keys() {
        wm.insert(k.clone(), json!(changed));
    }
    let index_dst = dst.join(INDEX);
    replace_entry(&index_dst)?;
    fs::write(&index_dst, serde_json::to_vec_pretty(&index)?)
        .with_context(|| format!("write {}", index_dst.display()))?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [src, stock, dst] = &args[..] else {
        bail!("usage: vision-transplant SRC_DIR STOCK_DIR DST_DIR");
    };
    run(src, stock, dst)
}
