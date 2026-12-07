//! Tokenize lines of a UTF-8 file with mob's GGUF tokenizer (works on header-only GGUF snapshots).
//! usage: tokenize GGUF TEXTFILE [chat:EFFORT]  -> one line of comma-separated ids per input line ("\n" escapes allowed)
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let m = mob_gguf::GgufModel::open_header(&a[0]).expect("gguf header");
    let tok = mob_core::tokenizer::Tokenizer::from_gguf(&m).expect("tokenizer");
    for line in std::fs::read_to_string(&a[1]).unwrap().lines() {
        let mut s = line.replace("\\n", "\n");
        if let Some(e) = a.get(2).and_then(|x| x.strip_prefix("chat:")) {
            s = mob_core::tokenizer::Tokenizer::chat_prompt(&s, e);
        }
        let ids = tok.encode(&s, true);
        let back = tok.decode(&ids);
        println!("{}{}", ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","), if back == s { "" } else { " ROUNDTRIP_FAIL" });
    }
}
