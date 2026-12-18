import { TrainingRow } from '../api/models';

const fmt = (v: number) => v.toFixed(2);
const fmtInt = (v: number) => v.toLocaleString('en-US');

/** What the loss chart shows, in words, for readers who cannot see it. Only picks values out of the rows. */
export function describeLoss(rows: readonly TrainingRow[], uniformLoss: number): string {
  if (rows.length === 0) return 'The log has no rows, so there is nothing to draw.';

  const first = rows[0];
  const last = rows[rows.length - 1];
  const measured = rows.filter((r) => r.validationLoss !== null);
  const parts = [
    `Training loss goes from ${fmt(first.trainLoss)} at step ${fmtInt(first.step)} to ${fmt(last.trainLoss)} at step ${fmtInt(last.step)}.`,
    `A model that guessed at random would have a loss of ${fmt(uniformLoss)}.`,
  ];

  if (measured.length === 0) {
    parts.push('The validation loss was not measured in this log.');
    return parts.join(' ');
  }

  let lowest = measured[0];
  for (const r of measured) if ((r.validationLoss as number) < (lowest.validationLoss as number)) lowest = r;
  const lastMeasured = measured[measured.length - 1];
  const above = measured.filter((r) => (r.validationLoss as number) > r.trainLoss).length;

  parts.push(
    `Validation loss was measured ${fmtInt(measured.length)} times and ends at ${fmt(lastMeasured.validationLoss as number)} at step ${fmtInt(lastMeasured.step)}.`,
    `Its lowest value is ${fmt(lowest.validationLoss as number)} at step ${fmtInt(lowest.step)}.`,
    above === measured.length
      ? 'The validation loss is above the training loss at every measurement.'
      : `The validation loss is above the training loss at ${fmtInt(above)} of ${fmtInt(measured.length)} measurements.`,
  );
  return parts.join(' ');
}

/** What the learning-rate chart shows. The warm-up end and the peak are read from the rows and the options. */
export function describeSchedule(rows: readonly TrainingRow[], warmupSteps: number): string {
  if (rows.length === 0) return 'The log has no rows, so there is nothing to draw.';
  let peak = rows[0];
  for (const r of rows) if (r.learningRate > peak.learningRate) peak = r;
  const last = rows[rows.length - 1];
  return (
    `The learning rate rises during the first ${fmtInt(warmupSteps)} steps (warm-up), reaches its highest logged value ` +
    `${peak.learningRate.toPrecision(3)} at step ${fmtInt(peak.step)}, then decays to ${last.learningRate.toPrecision(3)} at step ${fmtInt(last.step)}.`
  );
}
