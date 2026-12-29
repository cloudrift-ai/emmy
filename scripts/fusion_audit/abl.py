"""A copy of the old normal form with steps that an environment variable, ABL, switches off. Run in the copy's root."""
import re
N="crates/emmy-ir/src/normalize/"
SW=[("S","siblings.rs","pub(super) fn nests_over_shared_loops(body: &Body) -> Result<Body> {","Ok(body.clone())"),
("G","siblings.rs","pub(super) fn nests_that_go_on(body: &Body) -> Result<Body> {","Ok(body.clone())"),
("O","axes.rs","pub fn free_loops_in_storage_order(body: &Body) -> Result<Body> {","Ok(body.clone())"),
("W","axes.rs","pub(crate) fn loops_walked_forwards(body: &Body) -> Result<Body> {","Ok(body.clone())"),
("F","axes.rs","pub(crate) fn loops_from_their_first_trip(body: &Body) -> Result<Body> {","Ok(body.clone())"),
("D","digits.rs","pub fn nests_as_one_loop(body: &Body, ctx: &SimplifyCtx) -> Result<Body> {","Ok(body.clone())")]
for f,name in (("sums.rs","sums_in_parts"),("ranges.rs","guards_as_ranges"),("regions.rs","ranges_read")):
    s=open(N+f).read(); m=re.search(r"pub(?:\([a-z]+\))? fn "+name+r"\((\w+): &Body\) -> Result<Body> \{",s); assert m,(f,name)
    SW.append(({"sums_in_parts":"P","guards_as_ranges":"R","ranges_read":"R"}[name],f,m[0],f"Ok({m[1]}.clone())"))
for c,f,head,back in SW:
    s=open(N+f).read(); assert s.count(head)==1,(c,s.count(head))
    s=s.replace(head,head+f"\n    if super::off('{c}') {{ return {back}; }}"); open(N+f,"w").write(s)
s=open(N+"mod.rs").read()
s=s.replace("fn prepared(body: &Body","/// Whether the step `c` is switched off.\npub(super) fn off(c: char) -> bool {\n    static OFF: std::sync::OnceLock<String> = std::sync::OnceLock::new();\n    OFF.get_or_init(|| std::env::var(\"ABL\").unwrap_or_default()).contains(c)\n}\n\nfn prepared(body: &Body",1)
open(N+"mod.rs","w").write(s)
