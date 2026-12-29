#[test]
fn zz() {
    let at = "/private/tmp/claude-501/s/887249939262/scratchpad/cutkey/f/";
    let text = std::fs::read_to_string(format!("{at}body.txt")).unwrap();
    let body = crate::normalize::testing::body(&text);
    let t = std::time::Instant::now();
    let out = super::roll::chains_rolled(&body).unwrap();
    println!("rolled in {:?}", t.elapsed());
    std::fs::write(
        format!("{at}rolled.txt"),
        crate::text::body_text(&out).unwrap(),
    )
    .unwrap();
}
