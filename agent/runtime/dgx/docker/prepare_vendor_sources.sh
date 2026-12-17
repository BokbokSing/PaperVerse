#!/usr/bin/env sh
set -eu

vendor_root="${LOWPOLY_PROJECT_ROOT:-/workspace/low-poly}/vendor"
mkdir -p "$vendor_root"

checkout_repo() {
    target="$1"
    url="$2"
    revision="$3"
    if [ -d "$target/.git" ] && [ "$(git -C "$target" rev-parse HEAD)" = "$revision" ]; then
        return
    fi
    rm -rf "$target.tmp"
    git init -q "$target.tmp"
    git -C "$target.tmp" remote add origin "$url"
    git -C "$target.tmp" -c http.proxy= -c https.proxy= fetch -q --depth 1 origin "$revision"
    git -C "$target.tmp" checkout -q --detach FETCH_HEAD
    rm -rf "$target"
    mv "$target.tmp" "$target"
}

write_notice() {
    target="$1"
    notice="$2"
    printf '%s\n' "$notice" > "$target/NOTICE"
}

checkout_repo \
    "$vendor_root/Hunyuan3D-2" \
    "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git" \
    "${LOWPOLY_HUNYUAN3D_CODE_REVISION:-f8db63096c8282cb27354314d896feba5ba6ff8a}"
write_notice \
    "$vendor_root/Hunyuan3D-2" \
    "Tencent Hunyuan 3D 2.0 is licensed under the Tencent Hunyuan 3D 2.0 Community License Agreement, Copyright © 2025 Tencent. All Rights Reserved. The trademark rights of \"Tencent Hunyuan\" are owned by Tencent or its affiliate."

checkout_repo \
    "$vendor_root/Hunyuan3D-Part" \
    "https://github.com/Tencent-Hunyuan/Hunyuan3D-Part.git" \
    "${LOWPOLY_HUNYUAN_PART_CODE_REVISION:-e96be065375438962375b55326416291342958a7}"
write_notice \
    "$vendor_root/Hunyuan3D-Part" \
    "Tencent Hunyuan 3D-Part is licensed under the Tencent Hunyuan 3D-Part Community License Agreement, Copyright © 2025 Tencent. All Rights Reserved. The trademark rights of \"Tencent Hunyuan\" are owned by Tencent or its affiliate."

checkout_repo \
    "$vendor_root/PartField" \
    "https://github.com/nv-tlabs/PartField.git" \
    "${LOWPOLY_PARTFIELD_CODE_REVISION:-373025dbd283bb44cc4a6dc78c99994dbc91de32}"

checkout_repo \
    "$vendor_root/sam2" \
    "https://github.com/facebookresearch/sam2.git" \
    "${LOWPOLY_SAM2_CODE_REVISION:-2b90b9f5ceec907a1c18123530e92e794ad901a4}"

checkout_repo \
    "$vendor_root/sonata" \
    "https://github.com/facebookresearch/sonata.git" \
    "${LOWPOLY_SONATA_CODE_REVISION:-18c09ff8d713494f78a8213792262b910977a65d}"

checkout_repo \
    "$vendor_root/eva-decord" \
    "https://github.com/georgia-tech-db/eva-decord.git" \
    "${LOWPOLY_EVA_DECORD_CODE_REVISION:-97dc9b1a9fe335986a443115b44da2c96833c1bb}"
git -C "$vendor_root/eva-decord" -c http.proxy= -c https.proxy= submodule update --init --recursive

python3 /workspace/low-poly/agent/domain/scripts/download_modelscope_cuda_assets.py \
    --vendor-root "$vendor_root" \
    --report /workspace/low-poly/agent/domain/artifacts/modelscope/cuda_assets.json

exec python3 /workspace/low-poly/agent/domain/scripts/download_partfield_assets.py \
    --partfield-root "$vendor_root/PartField"
