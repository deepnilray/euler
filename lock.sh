#!/bin/bash
# lock.sh DIR NAME: tar DIR, encrypt with a one-time key, wrap that key with pub.pem
set -euo pipefail
umask 077; K=$(mktemp); trap 'rm -f "$K"' EXIT
openssl rand -hex 32 > "$K"
tar cf - "$1" | openssl enc -aes-256-ctr -pbkdf2 -salt -pass file:"$K" -out "$2.enc"
openssl pkeyutl -encrypt -pubin -inkey pub.pem -pkeyopt rsa_padding_mode:oaep -in "$K" -out "$2.key"
sha256sum "$2.enc" "$2.key" > "$2.sha"
