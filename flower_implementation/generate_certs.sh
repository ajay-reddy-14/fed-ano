#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
if [[ -e certs ]]; then
  echo "certs/ already exists. Move it aside before generating new TLS keys." >&2
  exit 1
fi
mkdir certs
cd certs
openssl genrsa -out ca_key.pem 4096
openssl req -x509 -new -key ca_key.pem -sha256 -days 3650 -out ca_crt.pem -subj "/CN=Local-CA"
openssl genrsa -out server_key.pem 4096
openssl req -new -key server_key.pem -out server.csr -subj "/CN=fl-server.local"
cat > server.ext <<'EXT'
basicConstraints=critical,CA:FALSE
keyUsage=critical,digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth
subjectAltName=DNS:fl-server.local,DNS:localhost,IP:127.0.0.1
EXT
openssl x509 -req -in server.csr -CA ca_crt.pem -CAkey ca_key.pem -CAcreateserial \
  -out server_crt.pem -days 365 -sha256 -extfile server.ext
openssl verify -CAfile ca_crt.pem -verify_hostname localhost server_crt.pem
echo "Fresh TLS material generated. Distribute only ca_crt.pem to clients."
