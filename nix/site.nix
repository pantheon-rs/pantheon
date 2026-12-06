# The GitHub Pages site: the mdBook in docs/ (the workspace overview plus
# each crate's guides from crates/<name>/docs/) with the workspace rustdoc
# under api/. Local links, including guide links into api/, are checked.
{
  pkgs,
  # The rustdoc check's output (target/doc).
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
    pkgs.lychee
  ];
  # lychee builds its HTTP client even with --offline.
  SSL_CERT_FILE = "${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt";
  buildPhase = ''
    runHook preBuild
    mdbook build docs --dest-dir "$out"
    api=$(dirname "$(find ${rustdoc} -path '*/mercury/index.html' -print -quit)")
    test -n "$api" && test "$api" != . || { echo "rustdoc output not found in ${rustdoc}"; exit 1; }
    cp -r "$(dirname "$api")" "$out/api"
    chmod -R u+w "$out/api"
    lychee --offline --no-progress --exclude-path "$out/api" --exclude-path "404\\.html" "$out"
    runHook postBuild
  '';
  dontInstall = true;
}
