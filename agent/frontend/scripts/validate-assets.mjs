import { readFile, readdir } from 'node:fs/promises';
import { extname, join, relative, resolve } from 'node:path';

const root = resolve(import.meta.dirname, '..');
const publicAssetsPath = join(root, 'public/assets');
const sourceCodePath = join(root, 'src');

async function listFiles(directory) {
  const entries = await readdir(directory, { withFileTypes: true });
  const files = [];

  for (const entry of entries) {
    const path = join(directory, entry.name);
    if (entry.isDirectory()) {
      files.push(...(await listFiles(path)));
    } else if (entry.isFile()) {
      files.push(path);
    }
  }

  return files;
}

const crcTable = new Uint32Array(256);
for (let index = 0; index < crcTable.length; index += 1) {
  let value = index;
  for (let bit = 0; bit < 8; bit += 1) {
    value = (value & 1) !== 0 ? 0xedb88320 ^ (value >>> 1) : value >>> 1;
  }
  crcTable[index] = value >>> 0;
}

function crc32(buffer, start, end) {
  let value = 0xffffffff;
  for (let index = start; index < end; index += 1) {
    value = crcTable[(value ^ buffer[index]) & 0xff] ^ (value >>> 8);
  }
  return (value ^ 0xffffffff) >>> 0;
}

function validatePng(buffer) {
  const signature = buffer.subarray(0, 8).toString('hex');
  if (signature !== '89504e470d0a1a0a') {
    throw new Error('Invalid PNG signature');
  }

  let offset = 8;
  let dimensions;
  let hasImageData = false;
  let hasEnd = false;

  while (offset < buffer.length) {
    if (offset + 12 > buffer.length) throw new Error('Truncated PNG chunk header');
    const length = buffer.readUInt32BE(offset);
    const type = buffer.toString('ascii', offset + 4, offset + 8);
    const chunkEnd = offset + 12 + length;
    if (chunkEnd > buffer.length) throw new Error(`Truncated PNG ${type} chunk`);

    const expectedCrc = buffer.readUInt32BE(offset + 8 + length);
    const actualCrc = crc32(buffer, offset + 4, offset + 8 + length);
    if (actualCrc !== expectedCrc) throw new Error(`Invalid PNG ${type} CRC`);

    if (type === 'IHDR')
      dimensions = [buffer.readUInt32BE(offset + 8), buffer.readUInt32BE(offset + 12)];
    if (type === 'IDAT') hasImageData = true;
    if (type === 'IEND') {
      hasEnd = true;
      if (length !== 0) throw new Error('Invalid PNG IEND length');
      if (chunkEnd !== buffer.length) throw new Error('Unexpected data after PNG IEND');
    }

    offset = chunkEnd;
  }

  if (!dimensions || !hasImageData || !hasEnd) throw new Error('Incomplete PNG structure');
  return dimensions;
}

function validateGlb(buffer) {
  if (buffer.length < 20 || buffer.toString('ascii', 0, 4) !== 'glTF') {
    throw new Error('Invalid GLB signature');
  }
  if (buffer.readUInt32LE(4) !== 2) throw new Error('Unsupported GLB version');
  if (buffer.readUInt32LE(8) !== buffer.length) throw new Error('GLB length does not match header');

  let offset = 12;
  let json;
  while (offset < buffer.length) {
    if (offset + 8 > buffer.length) throw new Error('Truncated GLB chunk header');
    const length = buffer.readUInt32LE(offset);
    const type = buffer.readUInt32LE(offset + 4);
    const chunkEnd = offset + 8 + length;
    if (chunkEnd > buffer.length) throw new Error('Truncated GLB chunk');
    if (type === 0x4e4f534a) {
      json = JSON.parse(
        buffer
          .subarray(offset + 8, chunkEnd)
          .toString('utf8')
          .replace(/\u0000+$/, ''),
      );
    }
    offset = chunkEnd;
  }

  if (offset !== buffer.length || json?.asset?.version !== '2.0') {
    throw new Error('Incomplete GLB 2.0 structure');
  }
  if (!Array.isArray(json.scenes) || !Array.isArray(json.nodes) || !Array.isArray(json.meshes)) {
    throw new Error('GLB scene graph is missing');
  }
}

function validateFileHeader(path, buffer) {
  const extension = extname(path).toLowerCase();

  switch (extension) {
    case '.png':
      validatePng(buffer);
      break;
    case '.jpg':
    case '.jpeg':
      if (
        buffer[0] !== 0xff ||
        buffer[1] !== 0xd8 ||
        buffer.lastIndexOf(Buffer.from([0xff, 0xd9])) < 2
      ) {
        throw new Error('Invalid or truncated JPEG');
      }
      break;
    case '.svg':
      if (!buffer.toString('utf8', 0, 512).includes('<svg')) throw new Error('Invalid SVG');
      break;
    case '.woff2':
      if (buffer.toString('ascii', 0, 4) !== 'wOF2') throw new Error('Invalid WOFF2 signature');
      break;
    case '.glb':
      validateGlb(buffer);
      break;
    default:
      throw new Error(`Unsupported runtime asset extension: ${extension}`);
  }
}

const runtimeAssets = await listFiles(publicAssetsPath);
const runtimeAssetUrls = new Set(
  runtimeAssets.map((path) => `/assets/${relative(publicAssetsPath, path).replaceAll('\\', '/')}`),
);

for (const path of runtimeAssets) {
  const projectPath = relative(root, path).replaceAll('\\', '/');
  const buffer = await readFile(path);
  if (buffer.length === 0) throw new Error(`Empty asset: ${projectPath}`);
  validateFileHeader(path, buffer);
}

const sourceFiles = await listFiles(sourceCodePath);
const referencedRuntimeAssets = new Set();
for (const path of sourceFiles) {
  const source = await readFile(path, 'utf8');
  if (source.includes('figma.com/api/mcp/asset')) {
    throw new Error(`Temporary Figma asset URL found in ${relative(root, path)}`);
  }
  for (const assetUrl of source.match(/\/assets\/[A-Za-z0-9._@/-]+/g) ?? []) {
    if (!runtimeAssetUrls.has(assetUrl)) {
      throw new Error(`Missing runtime asset ${assetUrl} referenced by ${relative(root, path)}`);
    }
    referencedRuntimeAssets.add(assetUrl);
  }
}

console.log(
  `Validated ${runtimeAssets.length} runtime assets and ${referencedRuntimeAssets.size} source references.`,
);
