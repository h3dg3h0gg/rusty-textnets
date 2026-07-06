//! MurmurHash implementations matching the `murmurhash` package spaCy uses.
//!
//! - [`hash64`] (MurmurHash64A, MurmurHash2 family): spaCy's
//!   `hash_string` / `get_string_id` — string → lexical attribute id.
//! - [`hash_id`] (thinc's specialized `MurmurHash3_x86_128_uint64`):
//!   thinc's `ops.hash`, which turns an attribute id into the four table
//!   keys of a Bloom `HashEmbed`.
//!
//! Both are validated against vectors exported from the live spaCy install
//! (`data/hash_vectors.json`).

/// MurmurHash64A (Austin Appleby). spaCy calls this with seed 1 on the
/// UTF-8 bytes of a string.
pub fn hash64(key: &[u8], seed: u64) -> u64 {
    const M: u64 = 0xc6a4_a793_5bd1_e995;
    const R: u32 = 47;
    let len = key.len();
    let mut h: u64 = seed ^ (len as u64).wrapping_mul(M);

    let n_blocks = len / 8;
    for i in 0..n_blocks {
        let mut k = u64::from_le_bytes(key[i * 8..i * 8 + 8].try_into().unwrap());
        k = k.wrapping_mul(M);
        k ^= k >> R;
        k = k.wrapping_mul(M);
        h ^= k;
        h = h.wrapping_mul(M);
    }

    let tail = &key[n_blocks * 8..];
    let rem = len & 7;
    if rem >= 7 {
        h ^= (tail[6] as u64) << 48;
    }
    if rem >= 6 {
        h ^= (tail[5] as u64) << 40;
    }
    if rem >= 5 {
        h ^= (tail[4] as u64) << 32;
    }
    if rem >= 4 {
        h ^= (tail[3] as u64) << 24;
    }
    if rem >= 3 {
        h ^= (tail[2] as u64) << 16;
    }
    if rem >= 2 {
        h ^= (tail[1] as u64) << 8;
    }
    if rem >= 1 {
        h ^= tail[0] as u64;
        h = h.wrapping_mul(M);
    }

    h ^= h >> R;
    h = h.wrapping_mul(M);
    h ^= h >> R;
    h
}

static SYMBOLS: std::sync::OnceLock<std::collections::HashMap<String, u64>> =
    std::sync::OnceLock::new();

fn symbols() -> &'static std::collections::HashMap<String, u64> {
    SYMBOLS.get_or_init(|| {
        serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/data/symbols.json"
        )))
        .expect("parse symbols.json")
    })
}

/// spaCy's `get_string_id`: reserved symbol strings (POS names, dependency
/// labels, attribute names, …) map to fixed small ids; everything else is
/// MurmurHash64A of the UTF-8 bytes with seed 1. The empty string maps to 0.
pub fn hash_string(s: &str) -> u64 {
    if s.is_empty() {
        return 0;
    }
    if let Some(&id) = symbols().get(s) {
        return id;
    }
    hash64(s.as_bytes(), 1)
}

#[inline]
fn fmix64(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^= h >> 33;
    h
}

/// thinc `ops.hash(ids, seed)` for one id: thinc's specialized
/// `MurmurHash3_x86_128_uint64` (a single-block x64-style body over the
/// 8-byte id), returning four u32 table keys.
pub fn hash_id(val: u64, seed: u32) -> [u32; 4] {
    let mut h1: u64 = val;
    h1 = h1.wrapping_mul(0x87c3_7b91_1142_53d5);
    h1 = h1.rotate_left(31);
    h1 = h1.wrapping_mul(0x4cf5_ad43_2745_937f);
    h1 ^= seed as u64;
    h1 ^= 8;
    let mut h2: u64 = seed as u64;
    h2 ^= 8;
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    h1 = fmix64(h1);
    h2 = fmix64(h2);
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    [
        (h1 & 0xffff_ffff) as u32,
        (h1 >> 32) as u32,
        (h2 & 0xffff_ffff) as u32,
        (h2 >> 32) as u32,
    ]
}
