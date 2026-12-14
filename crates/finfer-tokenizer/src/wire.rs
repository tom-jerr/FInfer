use std::io::{self, ErrorKind};
use std::path::PathBuf;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use crate::detokenizer::VocabTable;

pub const MAX_FRAME_BYTES: u32 = 64 << 20;

/// Transport endpoint supporting both Unix Domain Sockets (`unix:///path` or `/path`)
/// and local/network TCP (`tcp://host:port`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Endpoint {
    Unix(PathBuf),
    Tcp(String),
}

impl Endpoint {
    pub fn parse(raw: &str) -> Self {
        if let Some(addr) = raw.strip_prefix("tcp://") {
            Self::Tcp(addr.to_string())
        } else if let Some(path) = raw.strip_prefix("unix://") {
            Self::Unix(PathBuf::from(path))
        } else {
            Self::Unix(PathBuf::from(raw))
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MsgType {
    Tokenize = 1,
    Tokens = 2,
    Error = 3,
    GetVocab = 4,
    Vocab = 5,
}

impl TryFrom<u8> for MsgType {
    type Error = io::Error;

    fn try_from(value: u8) -> Result<Self, io::Error> {
        match value {
            1 => Ok(Self::Tokenize),
            2 => Ok(Self::Tokens),
            3 => Ok(Self::Error),
            4 => Ok(Self::GetVocab),
            5 => Ok(Self::Vocab),
            other => Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("unknown tokenizer wire msg type: {other}"),
            )),
        }
    }
}

pub async fn write_frame<W: AsyncWrite + Unpin>(
    writer: &mut W,
    msg_type: MsgType,
    payload: &[u8],
) -> io::Result<()> {
    let total_len = u32::try_from(payload.len() + 1).map_err(|_| {
        io::Error::new(
            ErrorKind::InvalidInput,
            "tokenizer frame exceeds u32 length",
        )
    })?;
    let mut header = [0u8; 5];
    header[..4].copy_from_slice(&total_len.to_le_bytes());
    header[4] = msg_type as u8;
    writer.write_all(&header).await?;
    if !payload.is_empty() {
        writer.write_all(payload).await?;
    }
    writer.flush().await
}

pub async fn read_frame<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> io::Result<Option<(MsgType, Vec<u8>)>> {
    let mut len_buf = [0u8; 4];
    match reader.read_exact(&mut len_buf).await {
        Ok(_) => {}
        Err(e) if e.kind() == ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let total_len = u32::from_le_bytes(len_buf);
    if total_len == 0 || total_len > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!("invalid tokenizer frame length: {total_len}"),
        ));
    }
    let mut type_buf = [0u8; 1];
    reader.read_exact(&mut type_buf).await?;
    let msg_type = MsgType::try_from(type_buf[0])?;
    let mut payload = vec![0u8; (total_len - 1) as usize];
    if !payload.is_empty() {
        reader.read_exact(&mut payload).await?;
    }
    Ok(Some((msg_type, payload)))
}

fn read_u32(buf: &[u8], off: &mut usize) -> io::Result<u32> {
    if buf.len().saturating_sub(*off) < 4 {
        return Err(io::Error::new(
            ErrorKind::UnexpectedEof,
            "truncated u32 in wire payload",
        ));
    }
    let v = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
    *off += 4;
    Ok(v)
}

fn read_i32(buf: &[u8], off: &mut usize) -> io::Result<i32> {
    Ok(read_u32(buf, off)? as i32)
}

fn read_u64(buf: &[u8], off: &mut usize) -> io::Result<u64> {
    if buf.len().saturating_sub(*off) < 8 {
        return Err(io::Error::new(
            ErrorKind::UnexpectedEof,
            "truncated u64 in wire payload",
        ));
    }
    let v = u64::from_le_bytes(buf[*off..*off + 8].try_into().unwrap());
    *off += 8;
    Ok(v)
}

pub fn encode_tokenize(req_id: u64, text: &str) -> Vec<u8> {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(12 + bytes.len());
    out.extend_from_slice(&req_id.to_le_bytes());
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
    out
}

pub fn decode_tokenize(payload: &[u8]) -> io::Result<(u64, String)> {
    let mut off = 0usize;
    let req_id = read_u64(payload, &mut off)?;
    let n = read_u32(payload, &mut off)? as usize;
    if payload.len().saturating_sub(off) < n {
        return Err(io::Error::new(
            ErrorKind::UnexpectedEof,
            "truncated tokenize text",
        ));
    }
    let text = std::str::from_utf8(&payload[off..off + n])
        .map_err(|_| io::Error::new(ErrorKind::InvalidData, "tokenize input is not valid UTF-8"))?
        .to_string();
    Ok((req_id, text))
}

pub fn encode_tokens(req_id: u64, ids: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + ids.len() * 4);
    out.extend_from_slice(&req_id.to_le_bytes());
    out.extend_from_slice(&(ids.len() as u32).to_le_bytes());
    for &id in ids {
        out.extend_from_slice(&id.to_le_bytes());
    }
    out
}

pub fn decode_tokens(payload: &[u8]) -> io::Result<(u64, Vec<i32>)> {
    let mut off = 0usize;
    let req_id = read_u64(payload, &mut off)?;
    let n = read_u32(payload, &mut off)? as usize;
    if payload.len().saturating_sub(off) < n * 4 {
        return Err(io::Error::new(
            ErrorKind::UnexpectedEof,
            "truncated token ids",
        ));
    }
    let mut ids = Vec::with_capacity(n);
    for _ in 0..n {
        ids.push(read_i32(payload, &mut off)?);
    }
    Ok((req_id, ids))
}

pub fn encode_error(req_id: u64, msg: &str) -> Vec<u8> {
    let bytes = msg.as_bytes();
    let mut out = Vec::with_capacity(12 + bytes.len());
    out.extend_from_slice(&req_id.to_le_bytes());
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
    out
}

pub fn decode_error(payload: &[u8]) -> io::Result<(u64, String)> {
    let mut off = 0usize;
    let req_id = read_u64(payload, &mut off)?;
    let n = read_u32(payload, &mut off)? as usize;
    if payload.len().saturating_sub(off) < n {
        return Err(io::Error::new(
            ErrorKind::UnexpectedEof,
            "truncated error message",
        ));
    }
    let msg = String::from_utf8_lossy(&payload[off..off + n]).into_owned();
    Ok((req_id, msg))
}

pub fn encode_vocab(pieces: &[Vec<u8>], special_ids: &[i32], eos_id: i32) -> Vec<u8> {
    let mut out = Vec::with_capacity(pieces.len() * 12 + special_ids.len() * 4 + 12);
    out.extend_from_slice(&(pieces.len() as u32).to_le_bytes());
    for piece in pieces {
        out.extend_from_slice(&(piece.len() as u32).to_le_bytes());
        out.extend_from_slice(piece);
    }
    out.extend_from_slice(&(special_ids.len() as u32).to_le_bytes());
    for &sid in special_ids {
        out.extend_from_slice(&sid.to_le_bytes());
    }
    out.extend_from_slice(&eos_id.to_le_bytes());
    out
}

pub fn decode_vocab(payload: &[u8]) -> io::Result<VocabTable> {
    let mut off = 0usize;
    let n_pieces = read_u32(payload, &mut off)? as usize;
    let mut pieces = Vec::with_capacity(n_pieces);
    for _ in 0..n_pieces {
        let len = read_u32(payload, &mut off)? as usize;
        if payload.len().saturating_sub(off) < len {
            return Err(io::Error::new(
                ErrorKind::UnexpectedEof,
                "truncated vocab piece",
            ));
        }
        pieces.push(payload[off..off + len].to_vec());
        off += len;
    }
    let n_special = read_u32(payload, &mut off)? as usize;
    let mut special_ids = Vec::with_capacity(n_special);
    for _ in 0..n_special {
        special_ids.push(read_i32(payload, &mut off)?);
    }
    let eos_id = read_i32(payload, &mut off)?;
    Ok(VocabTable::new(pieces, &special_ids, eos_id))
}
