import type { BeatsResponse } from "../backend";

export const REAL_CREDIT =
  "Real rows: MIT-BIH Arrhythmia Database (Moody and Mark 2001), PhysioNet (Goldberger et al. 2000), Open Data Commons Attribution License.";

export interface ExportBatch {
  /** "real", "dcgan" or "simdcgan" */
  source: string;
  response: BeatsResponse;
  /** The random state the batch was drawn with. */
  randomState: number;
}

const csvField = (v: string) => (/[",\n#]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v);

/**
 * The beats shown in the Generator lab as one CSV: a label per row (synthetic or real, which
 * model and checkpoint, which record), then the 216 samples. Two comment lines at the top
 * carry the synthetic notice and the credit for the real beats.
 */
export function beatsToCsv(batches: ExportBatch[], notice: string): string {
  const length = batches.find((b) => b.response.values.length)?.response.values[0].length ?? 216;
  const samples = Array.from({ length }, (_, i) => `s${String(i).padStart(3, "0")}`);
  const lines = [
    `# ${notice}`,
    `# ${REAL_CREDIT}`,
    ["source", "model", "class", "checkpoint_seed", "random_state", "synthetic", "record", ...samples].join(","),
  ];
  for (const { source, response, randomState } of batches) {
    const real = !response.synthetic;
    response.values.forEach((beat, i) => {
      const label = [
        real ? "real" : "synthetic",
        real ? "" : source,
        response.beat_type,
        real || response.info.seed === undefined ? "" : String(response.info.seed),
        String(randomState),
        String(response.synthetic),
        real ? String(response.info.records?.[i] ?? "") : "",
      ];
      lines.push([...label.map(csvField), ...beat.map((v) => Number(v.toPrecision(6)).toString())].join(","));
    });
  }
  return lines.join("\n") + "\n";
}
