use finfer_tokenizer::detokenizer::{
    split_utf8_boundary, StreamConfig, StreamDetokenizer, VocabTable, REPLACEMENT_CHAR,
};
use finfer_tokenizer::service::{gpt2_unicode_to_byte, raw_piece};
use finfer_tokenizer::wire::{
    decode_tokenize, decode_tokens, decode_vocab, encode_tokenize, encode_tokens, encode_vocab,
    read_frame, write_frame, Endpoint, MsgType,
};

#[test]
fn utf8_boundary_holds_incomplete_multibyte_chinese_and_emoji() {
    // "中" = E4 B8 AD, "🚀" = F0 9F 9A 80
    let text = "中🚀";
    let bytes = text.as_bytes();

    // Split after 2 bytes of "中"
    let (v0, rem0) = split_utf8_boundary(&bytes[..2]);
    assert_eq!(v0, "");
    assert_eq!(rem0, &bytes[..2]);

    // Feed third byte -> emits "中"
    let mut combined = rem0.clone();
    combined.push(bytes[2]);
    let (v1, rem1) = split_utf8_boundary(&combined);
    assert_eq!(v1, "中");
    assert!(rem1.is_empty());

    // Feed 3 bytes of 4-byte emoji -> held back cleanly
    let (v2, rem2) = split_utf8_boundary(&bytes[3..6]);
    assert_eq!(v2, "");
    assert_eq!(rem2, &bytes[3..6]);

    combined = rem2;
    combined.push(bytes[6]);
    let (v3, rem3) = split_utf8_boundary(&combined);
    assert_eq!(v3, "🚀");
    assert!(rem3.is_empty());

    // Invalid lead byte replaced cleanly with U+FFFD
    let (v4, rem4) = split_utf8_boundary(&[0xFF, b'a']);
    assert_eq!(v4, format!("{REPLACEMENT_CHAR}a"));
    assert!(rem4.is_empty());
}

#[test]
fn stream_detokenizer_handles_split_utf8_special_tokens_and_stop_strings() {
    let zhong = "中".as_bytes().to_vec();
    let vocab = VocabTable::new(
        vec![
            b"hello".to_vec(),      // 0
            b" world".to_vec(),     // 1
            zhong[..2].to_vec(),    // 2
            zhong[2..].to_vec(),    // 3
            b"<|im_end|>".to_vec(), // 4 (special)
            b"ST".to_vec(),         // 5
            b"OP".to_vec(),         // 6
            b"!".to_vec(),          // 7
        ],
        &[4],
        4,
    );
    let mut detok = StreamDetokenizer::new(vocab);
    detok.add_request(
        1,
        StreamConfig {
            stop_token_ids: vec![4],
            stop_strings: vec!["STOP!".to_string()],
            skip_special_tokens: true,
            include_stop_str: false,
        },
    );

    assert_eq!(detok.step(1, 0).delta, "hello");
    detok.remove_request(1);
    detok.add_request(
        2,
        StreamConfig {
            stop_token_ids: vec![4],
            stop_strings: vec!["STOP!".to_string()],
            skip_special_tokens: true,
            include_stop_str: false,
        },
    );

    let mut out = String::new();
    for tok in [0, 1, 2, 4, 3, 5, 6] {
        let r = detok.step(2, tok);
        out.push_str(&r.delta);
        if r.stopped {
            break;
        }
    }
    // Note: tok 2 holds 2 bytes of "中"; tok 4 is EOS -> flush appends U+FFFD!
    assert_eq!(out, format!("hello world{REPLACEMENT_CHAR}"));

    detok.add_request(
        3,
        StreamConfig {
            stop_token_ids: vec![4],
            stop_strings: vec!["STOP!".to_string()],
            skip_special_tokens: true,
            include_stop_str: false,
        },
    );
    let s0 = detok.step(3, 0);
    assert_eq!(s0.delta, "hello");
    let s1 = detok.step(3, 5); // "ST" held back
    assert_eq!(s1.delta, "");
    let s2 = detok.step(3, 6); // "OP" held back
    assert_eq!(s2.delta, "");
    let s3 = detok.step(3, 7); // "!" triggers "STOP!" stop
    assert!(s3.stopped);
    assert_eq!(s3.matched_stop.as_deref(), Some("STOP!"));
    assert_eq!(s3.delta, "");
}

#[test]
fn gpt2_raw_piece_and_wire_codecs_roundtrip() {
    let u2b = gpt2_unicode_to_byte();
    // '\u{0120}' is GPT-2 escaped space (0x20)
    assert_eq!(raw_piece("\u{0120}Paris", &u2b), b" Paris");
    assert_eq!(raw_piece("▁hello", &u2b), b" hello");

    let tok_payload = encode_tokenize(42, "你好 Rust");
    assert_eq!(
        decode_tokenize(&tok_payload).unwrap(),
        (42, "你好 Rust".to_string())
    );

    let ids_payload = encode_tokens(42, &[1, 2, 3, 151645]);
    assert_eq!(
        decode_tokens(&ids_payload).unwrap(),
        (42, vec![1, 2, 3, 151645])
    );

    let vp = encode_vocab(&[b"hi".to_vec(), b"<eos>".to_vec()], &[1], 1);
    let vt = decode_vocab(&vp).unwrap();
    assert_eq!(vt.len(), 2);
    assert_eq!(vt.piece(0), b"hi");
    assert!(vt.is_special_id(1));
    assert_eq!(vt.eos_token_id, 1);

    assert_eq!(
        Endpoint::parse("tcp://127.0.0.1:9000"),
        Endpoint::Tcp("127.0.0.1:9000".into())
    );
    assert_eq!(
        Endpoint::parse("unix:///tmp/a.sock"),
        Endpoint::Unix("/tmp/a.sock".into())
    );
    assert_eq!(
        Endpoint::parse("/tmp/b.sock"),
        Endpoint::Unix("/tmp/b.sock".into())
    );
}

#[tokio::test]
async fn async_wire_frame_roundtrip() {
    let (mut c, mut s) = tokio::io::duplex(4096);
    let payload = encode_tokenize(7, "test frame");
    write_frame(&mut c, MsgType::Tokenize, &payload)
        .await
        .unwrap();
    drop(c);

    let frame = read_frame(&mut s).await.unwrap().unwrap();
    assert_eq!(frame.0, MsgType::Tokenize);
    assert_eq!(
        decode_tokenize(&frame.1).unwrap(),
        (7, "test frame".to_string())
    );
    assert!(read_frame(&mut s).await.unwrap().is_none());
}
