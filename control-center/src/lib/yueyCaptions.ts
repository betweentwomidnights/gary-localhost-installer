// Mirrors caption_metadata in yuey.cpp's tools/training/dataset.cpp. A caption
// needs a tempo and a major or minor key; its style is every comma-separated
// part that is neither.
const tempoPart = /^\d+(?:\.\d+)?\s*bpm$/i;
const keyPart = /^[A-G][#b♯♭]?\s+(?:major|minor)$/i;
const tempo = /(?<![\p{L}\p{N}])(\d+(?:\.\d+)?)\s*bpm(?![\p{L}\p{N}])/iu;
const key = /(?<![\p{L}\p{N}])[A-G][#b♯♭]?\s+(?:major|minor)(?![\p{L}\p{N}])/iu;

export const yueyStarterCaption = "glitch hop, intricate breakbeat, 88 bpm, D minor";

export function yueyCaptionUsable(text: string): boolean {
  const bpm = Number(tempo.exec(text)?.[1]);
  return bpm >= 20 && bpm <= 400 && key.test(text);
}

export function yueyCaptionStyle(text: string): string {
  return text
    .split(",")
    .map((part) => part.trim())
    .filter((part) => part && !tempoPart.test(part) && !keyPart.test(part))
    .join(", ");
}
