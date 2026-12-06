use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::Command;

use serde_json::{Value, json};

struct Tensor {
    name: &'static str,
    dtype: &'static str,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn tensor(name: &'static str, dtype: &'static str, shape: &[usize], data: Vec<u8>) -> Tensor {
    Tensor {
        name,
        dtype,
        shape: shape.to_vec(),
        data,
    }
}

fn pattern(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
        .collect()
}

fn u16_le(values: impl Iterator<Item = u16>) -> Vec<u8> {
    values.flat_map(u16::to_le_bytes).collect()
}

fn write_safetensors(path: &Path, tensors: &[Tensor], metadata: Option<Value>) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for t in tensors {
        let begin = data.len();
        data.extend_from_slice(&t.data);
        header.insert(
            t.name.to_string(),
            json!({"dtype": t.dtype, "shape": t.shape, "data_offsets": [begin, data.len()]}),
        );
    }
    if let Some(m) = metadata {
        header.insert("__metadata__".to_string(), m);
    }
    let raw = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut out = (raw.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&raw);
    out.extend_from_slice(&data);
    fs::write(path, out).unwrap();
}

struct Parsed {
    header_len: usize,
    header: serde_json::Map<String, Value>,
    data: Vec<u8>,
}

fn read_safetensors(path: &Path) -> Parsed {
    let bytes = fs::read(path).unwrap();
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    Parsed {
        header_len: n,
        header: header.as_object().unwrap().clone(),
        data: bytes[8 + n..].to_vec(),
    }
}

impl Parsed {
    fn tensor(&self, name: &str) -> (String, Vec<usize>, &[u8]) {
        let v = &self.header[name];
        let offs = v["data_offsets"].as_array().unwrap();
        let (a, b) = (
            offs[0].as_u64().unwrap() as usize,
            offs[1].as_u64().unwrap() as usize,
        );
        let shape = v["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d.as_u64().unwrap() as usize)
            .collect();
        (v["dtype"].as_str().unwrap().to_string(), shape, &self.data[a..b])
    }
}

const SHARD1: &str = "model-00001-of-00002.safetensors";
const SHARD2: &str = "model-00002-of-00002.safetensors";
const PATCH: [usize; 5] = [2, 2, 3, 4, 5];

fn src_shard1() -> Vec<Tensor> {
    vec![
        tensor("model.language_model.embed_tokens.weight", "BF16", &[4, 3], pattern(24, 1)),
        tensor("model.language_model.layers.0.mlp.weight", "F16", &[2, 2], pattern(8, 2)),
    ]
}

fn src_shard2() -> Vec<Tensor> {
    vec![
        tensor("model.language_model.layers.1.a.weight", "F16", &[3, 2], pattern(12, 3)),
        tensor("model.visual.blocks.0.attn.qkv.suh", "F16", &[8], pattern(16, 4)),
        tensor("model.language_model.layers.1.b.weight", "I16", &[5], pattern(10, 5)),
        tensor("model.visual.blocks.0.attn.qkv.trellis", "I16", &[2, 3, 4], pattern(48, 6)),
        tensor("lm_head.weight", "I32", &[2, 3], pattern(24, 7)),
        tensor("model.visual.blocks.0.norm1.weight", "BF16", &[6], pattern(12, 8)),
        tensor("model.language_model.norm.weight", "BF16", &[7], pattern(14, 9)),
    ]
}

fn stock_tensors(with_vision: bool) -> Vec<Tensor> {
    let count: usize = PATCH.iter().product();
    let mut v = vec![tensor(
        "language_model.model.norm.weight",
        "BF16",
        &[4],
        pattern(8, 10),
    )];
    if with_vision {
        v.extend([
            tensor(
                "vision_tower.patch_embed.proj.weight",
                "BF16",
                &PATCH,
                u16_le(0..count as u16),
            ),
            tensor(
                "vision_tower.blocks.0.attn.qkv.weight",
                "BF16",
                &[3, 4],
                pattern(24, 11),
            ),
            tensor("vision_tower.blocks.0.norm1.weight", "BF16", &[6], pattern(12, 12)),
        ]);
    }
    v
}

fn setup(root: &Path, with_vision: bool) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
    let (src, stock, dst) = (root.join("src"), root.join("stock"), root.join("dst"));
    for d in [&src, &stock, &dst] {
        fs::create_dir(d).unwrap();
    }
    write_safetensors(&src.join(SHARD1), &src_shard1(), None);
    write_safetensors(
        &src.join(SHARD2),
        &src_shard2(),
        Some(json!({"format": "pt", "quant": "exl3"})),
    );
    let mut wm = serde_json::Map::new();
    for t in src_shard1() {
        wm.insert(t.name.to_string(), json!(SHARD1));
    }
    for t in src_shard2() {
        wm.insert(t.name.to_string(), json!(SHARD2));
    }
    fs::write(
        src.join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({"metadata": {"total_size": 1234}, "weight_map": wm})).unwrap(),
    )
    .unwrap();
    fs::write(src.join("config.json"), b"{\"model_type\":\"qwen\"}").unwrap();
    write_safetensors(&stock.join("model.safetensors"), &stock_tensors(with_vision), None);
    (src, stock, dst)
}

fn run(src: &Path, stock: &Path, dst: &Path) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_vision-transplant"))
        .args([src, stock, dst])
        .output()
        .unwrap()
}

#[test]
fn transplants_stock_vision_tower() {
    let tmp = tempfile::tempdir().unwrap();
    let (src, stock, dst) = setup(tmp.path(), true);
    fs::write(dst.join("config.json"), b"stale").unwrap();

    let out = run(&src, &stock, &dst);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains(SHARD2), "stdout: {stdout}");
    assert!(!stdout.contains(SHARD1), "stdout: {stdout}");

    for name in [SHARD1, "config.json"] {
        let p = dst.join(name);
        assert!(fs::symlink_metadata(&p).unwrap().file_type().is_symlink());
        assert_eq!(fs::read_link(&p).unwrap(), src.join(name).canonicalize().unwrap());
    }
    let shard2 = dst.join(SHARD2);
    assert!(fs::symlink_metadata(&shard2).unwrap().file_type().is_file());

    let parsed = read_safetensors(&shard2);
    assert_eq!(parsed.header_len % 8, 0);
    assert_eq!(
        parsed.header["__metadata__"],
        json!({"format": "pt", "quant": "exl3"})
    );

    for t in src_shard2().iter().filter(|t| !t.name.starts_with("model.visual.")) {
        let (dtype, shape, data) = parsed.tensor(t.name);
        assert_eq!(dtype, t.dtype, "{}", t.name);
        assert_eq!(shape, t.shape, "{}", t.name);
        assert_eq!(data, &t.data[..], "{}", t.name);
    }
    let stock_parsed = read_safetensors(&stock.join("model.safetensors"));
    let visual: Vec<&String> = parsed
        .header
        .keys()
        .filter(|k| k.starts_with("model.visual."))
        .collect();
    assert_eq!(
        visual,
        [
            "model.visual.blocks.0.attn.qkv.weight",
            "model.visual.blocks.0.norm1.weight",
            "model.visual.patch_embed.proj.weight",
        ]
    );
    for name in ["blocks.0.attn.qkv.weight", "blocks.0.norm1.weight"] {
        let (dtype, shape, data) = parsed.tensor(&format!("model.visual.{name}"));
        let (sdtype, sshape, sdata) = stock_parsed.tensor(&format!("vision_tower.{name}"));
        assert_eq!(dtype, "BF16");
        assert_eq!(sdtype, "BF16");
        assert_eq!(shape, sshape);
        assert_eq!(data, sdata);
    }

    let (dtype, shape, data) = parsed.tensor("model.visual.patch_embed.proj.weight");
    assert_eq!(dtype, "BF16");
    let [o_n, d_n, h_n, w_n, c_n] = PATCH;
    assert_eq!(shape, [o_n, c_n, d_n, h_n, w_n]);
    let elems: Vec<u16> = data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect();
    assert_eq!(elems.len(), PATCH.iter().product::<usize>());
    for o in 0..o_n {
        for c in 0..c_n {
            for d in 0..d_n {
                for h in 0..h_n {
                    for w in 0..w_n {
                        let got = elems[(((o * c_n + c) * d_n + d) * h_n + h) * w_n + w];
                        let want = (((o * d_n + d) * h_n + h) * w_n + w) * c_n + c;
                        assert_eq!(got as usize, want, "[{o},{c},{d},{h},{w}]");
                    }
                }
            }
        }
    }

    let mut ranges: Vec<(u64, u64)> = parsed
        .header
        .iter()
        .filter(|(k, _)| *k != "__metadata__")
        .map(|(_, v)| {
            let o = v["data_offsets"].as_array().unwrap();
            (o[0].as_u64().unwrap(), o[1].as_u64().unwrap())
        })
        .collect();
    ranges.sort();
    let mut pos = 0;
    for (a, b) in ranges {
        assert_eq!(a, pos);
        pos = b;
    }
    assert_eq!(pos, parsed.data.len() as u64);

    let index_path = dst.join("model.safetensors.index.json");
    assert!(fs::symlink_metadata(&index_path).unwrap().file_type().is_file());
    let index: Value = serde_json::from_slice(&fs::read(&index_path).unwrap()).unwrap();
    assert_eq!(index["metadata"], json!({"total_size": 1234}));
    let wm: BTreeMap<String, String> =
        serde_json::from_value(index["weight_map"].clone()).unwrap();
    let mut expected = BTreeMap::new();
    for t in src_shard1() {
        expected.insert(t.name.to_string(), SHARD1.to_string());
    }
    for t in src_shard2().iter().filter(|t| !t.name.starts_with("model.visual.")) {
        expected.insert(t.name.to_string(), SHARD2.to_string());
    }
    for k in &visual {
        expected.insert(k.to_string(), SHARD2.to_string());
    }
    assert_eq!(wm, expected);

    let source_index: Value =
        serde_json::from_slice(&fs::read(src.join("model.safetensors.index.json")).unwrap())
            .unwrap();
    assert!(source_index["weight_map"]
        .as_object()
        .unwrap()
        .contains_key("model.visual.blocks.0.attn.qkv.trellis"));
}

#[test]
fn fails_without_stock_vision_tower() {
    let tmp = tempfile::tempdir().unwrap();
    let (src, stock, dst) = setup(tmp.path(), false);
    let out = run(&src, &stock, &dst);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("vision_tower"));
}
