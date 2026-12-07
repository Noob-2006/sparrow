//! ggml tensor types. Block layouts follow ggml-common.h exactly.

/// Quantization / storage type of a tensor. Discriminants are NOT the ggml ids; use [`QType::ggml_id`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum QType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_K,
    IQ2_XXS,
    IQ2_XS,
    IQ2_S,
    IQ3_XXS,
    IQ3_S,
    IQ1_S,
    IQ1_M,
    IQ4_NL,
    IQ4_XS,
    I8,
    I16,
    I32,
    I64,
    F64,
}

impl QType {
    pub const ALL: &'static [QType] = &[
        QType::F32, QType::F16, QType::BF16, QType::Q4_0, QType::Q4_1, QType::Q5_0, QType::Q5_1, QType::Q8_0,
        QType::Q2_K, QType::Q3_K, QType::Q4_K, QType::Q5_K, QType::Q6_K, QType::Q8_K, QType::IQ2_XXS,
        QType::IQ2_XS, QType::IQ2_S, QType::IQ3_XXS, QType::IQ3_S, QType::IQ1_S, QType::IQ1_M, QType::IQ4_NL,
        QType::IQ4_XS, QType::I8, QType::I16, QType::I32, QType::I64, QType::F64,
    ];

    /// ggml `enum ggml_type` value (as stored in GGUF).
    pub fn ggml_id(self) -> u32 {
        use QType::*;
        match self {
            F32 => 0, F16 => 1, Q4_0 => 2, Q4_1 => 3, Q5_0 => 6, Q5_1 => 7, Q8_0 => 8, Q2_K => 10, Q3_K => 11,
            Q4_K => 12, Q5_K => 13, Q6_K => 14, Q8_K => 15, IQ2_XXS => 16, IQ2_XS => 17, IQ3_XXS => 18,
            IQ1_S => 19, IQ4_NL => 20, IQ3_S => 21, IQ2_S => 22, IQ4_XS => 23, I8 => 24, I16 => 25, I32 => 26,
            I64 => 27, F64 => 28, IQ1_M => 29, BF16 => 30,
        }
    }

    pub fn from_ggml_id(id: u32) -> Option<QType> {
        QType::ALL.iter().copied().find(|t| t.ggml_id() == id)
    }

    /// Elements per block.
    pub fn block_size(self) -> usize {
        use QType::*;
        match self {
            F32 | F16 | BF16 | I8 | I16 | I32 | I64 | F64 => 1,
            Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | IQ4_NL => 32,
            _ => 256,
        }
    }

    /// Bytes per block.
    pub fn type_size(self) -> usize {
        use QType::*;
        match self {
            F32 | I32 => 4,
            F16 | BF16 | I16 => 2,
            I8 => 1,
            I64 | F64 => 8,
            Q4_0 => 18,
            Q4_1 => 20,
            Q5_0 => 22,
            Q5_1 => 24,
            Q8_0 => 34,
            Q2_K => 84,
            Q3_K => 110,
            Q4_K => 144,
            Q5_K => 176,
            Q6_K => 210,
            Q8_K => 292,
            IQ2_XXS => 66,
            IQ2_XS => 74,
            IQ2_S => 82,
            IQ3_XXS => 98,
            IQ3_S => 110,
            IQ1_S => 50,
            IQ1_M => 56,
            IQ4_NL => 18,
            IQ4_XS => 136,
        }
    }

    /// Bytes of a row of `n` elements (n must be a multiple of block_size).
    pub fn row_bytes(self, n: usize) -> usize {
        debug_assert!(n % self.block_size() == 0, "{self:?}: {n} not multiple of {}", self.block_size());
        n / self.block_size() * self.type_size()
    }

    pub fn bits_per_weight(self) -> f64 {
        self.type_size() as f64 * 8.0 / self.block_size() as f64
    }

    pub fn is_quantized(self) -> bool {
        self.block_size() > 1
    }

    /// The activation format ggml's CPU `vec_dot` pairs with this weight type
    /// (`type_traits_cpu[t].vec_dot_type`). The scalar reference dot follows the same convention.
    pub fn vec_dot_type(self) -> QType {
        use QType::*;
        match self {
            Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | IQ4_NL => Q8_0, // (Q4_1/Q5_1 use Q8_1 in ggml; we use Q8_0+sum)
            Q2_K | Q3_K | Q4_K | Q5_K | Q6_K | IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | IQ3_S | IQ1_S | IQ1_M
            | IQ4_XS => Q8_K,
            F16 => F16,
            BF16 => BF16,
            _ => F32,
        }
    }

    pub fn name(self) -> &'static str {
        use QType::*;
        match self {
            F32 => "F32", F16 => "F16", BF16 => "BF16", Q4_0 => "Q4_0", Q4_1 => "Q4_1", Q5_0 => "Q5_0",
            Q5_1 => "Q5_1", Q8_0 => "Q8_0", Q2_K => "Q2_K", Q3_K => "Q3_K", Q4_K => "Q4_K", Q5_K => "Q5_K",
            Q6_K => "Q6_K", Q8_K => "Q8_K", IQ2_XXS => "IQ2_XXS", IQ2_XS => "IQ2_XS", IQ2_S => "IQ2_S",
            IQ3_XXS => "IQ3_XXS", IQ3_S => "IQ3_S", IQ1_S => "IQ1_S", IQ1_M => "IQ1_M", IQ4_NL => "IQ4_NL",
            IQ4_XS => "IQ4_XS", I8 => "I8", I16 => "I16", I32 => "I32", I64 => "I64", F64 => "F64",
        }
    }

    pub fn from_name(s: &str) -> Option<QType> {
        QType::ALL.iter().copied().find(|t| t.name().eq_ignore_ascii_case(s))
    }
}

impl std::fmt::Display for QType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// A borrowed 2-D quantized matrix: `shape = [rows (out), cols (in)]`, row-major, each row
/// `qtype.row_bytes(cols)` bytes (ggml layout: ne0 = cols, ne1 = rows).
#[derive(Copy, Clone, Debug)]
pub struct QTensorView<'a> {
    pub qtype: QType,
    pub shape: [usize; 2],
    pub data: &'a [u8],
}

impl<'a> QTensorView<'a> {
    pub fn new(qtype: QType, shape: [usize; 2], data: &'a [u8]) -> Self {
        assert_eq!(data.len(), qtype.row_bytes(shape[1]) * shape[0], "QTensorView size mismatch for {qtype:?} {shape:?}");
        QTensorView { qtype, shape, data }
    }
    pub fn rows(&self) -> usize {
        self.shape[0]
    }
    pub fn cols(&self) -> usize {
        self.shape[1]
    }
    pub fn row_bytes(&self) -> usize {
        self.qtype.row_bytes(self.shape[1])
    }
    pub fn row(&self, r: usize) -> &'a [u8] {
        let rb = self.row_bytes();
        &self.data[r * rb..(r + 1) * rb]
    }
    /// Rows `r0..r1` as a sub-view.
    pub fn rows_range(&self, r0: usize, r1: usize) -> QTensorView<'a> {
        let rb = self.row_bytes();
        QTensorView { qtype: self.qtype, shape: [r1 - r0, self.shape[1]], data: &self.data[r0 * rb..r1 * rb] }
    }
}
