//! OpenAI-compatible server. `moe-serve --mock` runs the toy model; the integration build
//! passes the real model to `moe_serve::setup::serve_blocking`.
fn main() {
    let args = match moe_serve::setup::parse_args(std::env::args().skip(1)) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    if let Err(e) = moe_serve::setup::serve_blocking(&args, None) {
        eprintln!("moe-serve: {e:#}");
        std::process::exit(1);
    }
}
