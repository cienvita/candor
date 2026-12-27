//! Candor engine: a safe wrapper over llama.cpp (MIT) through a small C shim
//! (`shim.cpp`). Loads a GGUF model, runs prompts, captures the residual stream
//! at every layer, applies LoRA adapters, reads weights and writes adapters.
//!
//! See DESIGN.md section 4. Checked against llama.cpp `fc504f91d`.

use std::ffi::{c_char, c_int, c_longlong, c_void, CString};
use std::fmt;
use std::marker::PhantomData;

#[derive(Debug)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error(msg.into()))
}

fn cstr(s: &str) -> Result<CString> {
    CString::new(s).map_err(|_| Error(format!("string contains a NUL byte: {s:?}")))
}

extern "C" {
    fn cd_load(path: *const c_char, n_gpu_layers: c_int, verbose: c_int) -> *mut c_void;
    fn cd_model_free(m: *mut c_void);
    fn cd_n_layer(m: *const c_void) -> c_int;
    fn cd_n_embd(m: *const c_void) -> c_int;
    fn cd_n_vocab(m: *const c_void) -> c_int;
    fn cd_meta(m: *const c_void, key: *const c_char, buf: *mut c_char, len: c_int) -> c_int;
    fn cd_tokenize(m: *const c_void, text: *const c_char, len: c_int, out: *mut c_int, max: c_int, special: c_int) -> c_int;
    fn cd_piece(m: *const c_void, token: c_int, buf: *mut c_char, len: c_int) -> c_int;
    fn cd_ctx_new(m: *mut c_void, n_ctx: c_int) -> *mut c_void;
    fn cd_ctx_free(x: *mut c_void);
    fn cd_eval(x: *mut c_void, tokens: *const c_int, n: c_int, capture: *mut f32, logits: *mut f32) -> c_int;
    fn cd_generate(x: *mut c_void, n_prompt: c_int, out: *mut c_int, max_new: c_int) -> c_int;
    fn cd_adapter_load(m: *mut c_void, path: *const c_char) -> *mut c_void;
    fn cd_set_adapter(x: *mut c_void, adapter: *mut c_void, scale: f32) -> c_int;
    fn cd_gguf_open(path: *const c_char) -> *mut c_void;
    fn cd_gguf_free(h: *mut c_void);
    fn cd_gguf_dims(h: *const c_void, name: *const c_char, dims: *mut c_longlong) -> c_int;
    fn cd_gguf_read(h: *const c_void, name: *const c_char, out: *mut f32) -> c_int;
    fn cd_lora_new(arch: *const c_char, data_bytes: usize, n_tensors: c_int) -> *mut c_void;
    fn cd_lora_add(w: *mut c_void, tensor: *const c_char, a: *const f32, d_in: c_longlong, b: *const f32, d_out: c_longlong) -> c_int;
    fn cd_lora_write(w: *mut c_void, path: *const c_char) -> c_int;
}

/// A loaded model. Not `Send`: llama.cpp objects stay on one thread here.
pub struct Model {
    ptr: *mut c_void,
}

impl Model {
    /// Loads a GGUF. `n_gpu_layers < 0` puts every layer on the GPU.
    pub fn load(path: &str, n_gpu_layers: i32, verbose: bool) -> Result<Self> {
        let p = cstr(path)?;
        let ptr = unsafe { cd_load(p.as_ptr(), n_gpu_layers, verbose as c_int) };
        if ptr.is_null() {
            return err(format!("cannot load model {path}"));
        }
        Ok(Model { ptr })
    }

    pub fn n_layer(&self) -> usize {
        unsafe { cd_n_layer(self.ptr) as usize }
    }
    pub fn n_embd(&self) -> usize {
        unsafe { cd_n_embd(self.ptr) as usize }
    }
    pub fn n_vocab(&self) -> usize {
        unsafe { cd_n_vocab(self.ptr) as usize }
    }

    /// A string value from the model's GGUF metadata.
    pub fn meta(&self, key: &str) -> Option<String> {
        let k = cstr(key).ok()?;
        let mut buf = vec![0u8; 512];
        let n = unsafe { cd_meta(self.ptr, k.as_ptr(), buf.as_mut_ptr() as *mut c_char, buf.len() as c_int) };
        if n < 0 {
            return None;
        }
        buf.truncate((n as usize).min(511));
        String::from_utf8(buf).ok()
    }

    /// Tokenizes `text`. With `special`, control tokens in the text (chat
    /// template markers) are parsed and the model's own BOS rule is applied.
    pub fn tokenize(&self, text: &str, special: bool) -> Result<Vec<i32>> {
        let mut out = vec![0i32; text.len() + 8];
        let n = unsafe {
            cd_tokenize(self.ptr, text.as_ptr() as *const c_char, text.len() as c_int,
                        out.as_mut_ptr(), out.len() as c_int, special as c_int)
        };
        if n < 0 {
            return err("tokenize failed");
        }
        out.truncate(n as usize);
        Ok(out)
    }

    pub fn detokenize(&self, tokens: &[i32]) -> String {
        let mut bytes = Vec::new();
        let mut buf = [0u8; 256];
        for &t in tokens {
            let n = unsafe { cd_piece(self.ptr, t, buf.as_mut_ptr() as *mut c_char, buf.len() as c_int) };
            if n > 0 {
                bytes.extend_from_slice(&buf[..n as usize]);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn context(&self, n_ctx: usize) -> Result<Context<'_>> {
        let ptr = unsafe { cd_ctx_new(self.ptr, n_ctx as c_int) };
        if ptr.is_null() {
            return err("cannot create context");
        }
        Ok(Context { ptr, model: self })
    }

    /// Loads a LoRA adapter GGUF made for this model.
    pub fn adapter(&self, path: &str) -> Result<Adapter<'_>> {
        let p = cstr(path)?;
        let ptr = unsafe { cd_adapter_load(self.ptr, p.as_ptr()) };
        if ptr.is_null() {
            return err(format!("cannot load adapter {path}"));
        }
        Ok(Adapter { ptr, model: self.ptr, _model: PhantomData })
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { cd_model_free(self.ptr) }
    }
}

/// An adapter, freed with its model.
pub struct Adapter<'m> {
    ptr: *mut c_void,
    /// The model it was loaded for: llama.cpp frees it with that model.
    model: *mut c_void,
    _model: PhantomData<&'m Model>,
}

/// The result of one forward pass.
pub struct Eval {
    /// Next-token logits at the last prompt token, `n_vocab` long.
    pub logits: Vec<f32>,
    /// Residual stream at the last token of every layer, `n_layer * n_embd`,
    /// if capture was asked for.
    pub residuals: Option<Vec<f32>>,
}

pub struct Context<'m> {
    ptr: *mut c_void,
    model: &'m Model,
}

impl Context<'_> {
    /// Runs `tokens` through a cleared context.
    pub fn eval(&mut self, tokens: &[i32], capture: bool) -> Result<Eval> {
        let m = self.model;
        let mut logits = vec![0f32; m.n_vocab()];
        let mut residuals = capture.then(|| vec![0f32; m.n_layer() * m.n_embd()]);
        let cap = residuals.as_mut().map_or(std::ptr::null_mut(), |v| v.as_mut_ptr());
        let rc = unsafe { cd_eval(self.ptr, tokens.as_ptr(), tokens.len() as c_int, cap, logits.as_mut_ptr()) };
        match rc {
            0 => Ok(Eval { logits, residuals }),
            -1 => err(format!("prompt of {} tokens does not fit the context", tokens.len())),
            -3 => err("residual capture did not see every layer as f32 n_embd rows"),
            -4 => err("the model produced logits that are not finite"),
            _ => err("llama_decode failed"),
        }
    }

    /// Greedy completion of up to `max_new` tokens after `tokens`.
    pub fn complete(&mut self, tokens: &[i32], max_new: usize) -> Result<String> {
        self.eval(tokens, false)?;
        let mut out = vec![0i32; max_new];
        let n = unsafe { cd_generate(self.ptr, tokens.len() as c_int, out.as_mut_ptr(), max_new as c_int) };
        if n == -4 {
            return err("the model produced logits that are not finite");
        }
        if n < 0 {
            return err("llama_decode failed while generating");
        }
        Ok(self.model.detokenize(&out[..n as usize]))
    }

    /// Applies `adapter` at `scale`, replacing any other; `None` removes it.
    /// The adapter must have been loaded from this context's model.
    pub fn set_adapter(&mut self, adapter: Option<&Adapter<'_>>, scale: f32) -> Result<()> {
        if adapter.is_some_and(|a| a.model != self.model.ptr) {
            return err("adapter was loaded for a different model");
        }
        let p = adapter.map_or(std::ptr::null_mut(), |a| a.ptr);
        if unsafe { cd_set_adapter(self.ptr, p, scale) } != 0 {
            return err("cannot set adapter");
        }
        Ok(())
    }
}

impl Drop for Context<'_> {
    fn drop(&mut self) {
        unsafe { cd_ctx_free(self.ptr) }
    }
}

/// Weights read from a GGUF file, dequantized on request.
pub struct Weights {
    ptr: *mut c_void,
}

impl Weights {
    /// Loads the whole file's tensor data into host memory.
    pub fn open(path: &str) -> Result<Self> {
        let p = cstr(path)?;
        let ptr = unsafe { cd_gguf_open(p.as_ptr()) };
        if ptr.is_null() {
            return err(format!("cannot read weights from {path}"));
        }
        Ok(Weights { ptr })
    }

    /// A 2D tensor as f32: `(d_out, d_in, data)` with `d_out` rows of `d_in`.
    pub fn matrix(&self, name: &str) -> Result<(usize, usize, Vec<f32>)> {
        let n = cstr(name)?;
        let mut dims = [0 as c_longlong; 2];
        if unsafe { cd_gguf_dims(self.ptr, n.as_ptr(), dims.as_mut_ptr()) } != 0 {
            return err(format!("no 2D tensor named {name}"));
        }
        let (rows, cols) = (dims[0] as usize, dims[1] as usize);
        let mut data = vec![0f32; rows * cols];
        if unsafe { cd_gguf_read(self.ptr, n.as_ptr(), data.as_mut_ptr()) } != 0 {
            return err(format!("cannot dequantize {name}"));
        }
        Ok((rows, cols, data))
    }
}

impl Drop for Weights {
    fn drop(&mut self) {
        unsafe { cd_gguf_free(self.ptr) }
    }
}

/// One rank-1 update for a named weight: `W' = W + scale * b a^T`.
pub struct RankOnePair {
    pub tensor: String,
    /// `d_in` values.
    pub a: Vec<f32>,
    /// `d_out` values.
    pub b: Vec<f32>,
}

/// Writes a rank-1 LoRA adapter GGUF that llama.cpp can load for `arch`.
pub fn write_adapter(path: &str, arch: &str, pairs: &[RankOnePair]) -> Result<()> {
    let bytes: usize = pairs.iter().map(|p| (p.a.len() + p.b.len()) * 4 + 128).sum();
    let w = unsafe { cd_lora_new(cstr(arch)?.as_ptr(), bytes, pairs.len() as c_int) };
    for p in pairs {
        let name = cstr(&p.tensor)?;
        let rc = unsafe {
            cd_lora_add(w, name.as_ptr(), p.a.as_ptr(), p.a.len() as c_longlong, p.b.as_ptr(), p.b.len() as c_longlong)
        };
        if rc != 0 {
            return err(format!("cannot add adapter tensor {}", p.tensor));
        }
    }
    if unsafe { cd_lora_write(w, cstr(path)?.as_ptr()) } != 0 {
        return err(format!("cannot write {path}"));
    }
    Ok(())
}
