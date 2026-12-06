# The GitHub Pages site: the mdBook in docs/ (the workspace overview plus
# each crate's guides from crates/<name>/docs/) with the workspace rustdoc
# under api/. lychee checks every local link in the book, including guide
# links into api/; it does not scan the rustdoc pages themselves.
{
  pkgs,
  # The rustdoc check (crane's cargoDoc), which installs target/doc at
  # share/doc.
  rustdoc,
}:

let
  fs = pkgs.lib.fileset;
in
pkgs.stdenvNoCC.mkDerivation {
  name = "pantheon-site";
  src = fs.toSource {
    root = ../.;
    fileset = fs.unions [
      ../docs
      ../crates
    ];
  };
  nativeBuildInputs = [
    pkgs.mdbook
    pkgs.mdbook-mermaid
    pkgs.lychee
  ];
  # lychee builds its HTTP client even with --offline.
  SSL_CERT_FILE = "${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt";
  buildPhase = ''
    runHook preBuild
    # The Mermaid scripts that docs/book.toml loads ship with mdbook-mermaid.
    mdbook-mermaid install docs
    mdbook build docs --dest-dir "$out"
    api=${rustdoc}/share/doc
    test -f "$api/mercury/index.html" || { echo "no rustdoc at $api"; exit 1; }
    cp -r "$api" "$out/api"
    chmod -R u+w "$out/api"
    lychee --offline --no-progress --exclude-path "$out/api" --exclude-path "404\\.html" "$out"
    runHook postBuild
  '';
  dontInstall = true;
}
