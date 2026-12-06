//! Every guide page is run as a doctest through the `guides` module in
//! `lib.rs`, which lists the pages by hand.

#[test]
fn every_guide_is_doctested() {
    let lib = include_str!("../src/lib.rs");
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/docs/guide");
    for entry in std::fs::read_dir(dir).expect("docs/guide exists") {
        let name = entry.expect("readable entry").file_name();
        let name = name.to_string_lossy();
        assert!(
            lib.contains(&format!("\"../docs/guide/{name}\"")),
            "docs/guide/{name} is not listed in the guides module of src/lib.rs"
        );
    }
}
