#[test]
fn zz() {
    let text = std::fs::read_to_string(
        "/private/tmp/claude-501/s/887249939262/scratchpad/cutkey/f/body.txt",
    )
    .unwrap();
    let body = crate::normalize::testing::body(&text);
    let t = std::time::Instant::now();
    let out = super::roll::chains_rolled(&body).unwrap();
    println!("rolled in {:?}", t.elapsed());
    let text = crate::text::body_text(&out).unwrap();
    println!(
        "{}\n{}",
        text.lines().count(),
        text.chars().take(9000).collect::<String>()
    );
}
