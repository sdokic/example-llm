import { describeLoss, CHART, chartGeometry } from './loss-math';

describe('chartGeometry', () => {
  const points = [
    { step: 0, training: 3.3, validation: 3.4 },
    { step: 50, training: 1.5, validation: 1.6 },
    { step: 100, training: 0.5, validation: 0.7 },
  ];

  it('maps the first and last step to the left and right of the plot', () => {
    const g = chartGeometry(points, 3.33, 100);
    expect(g.trainingPoints[0].x).toBe(CHART.left);
    expect(g.trainingPoints[2].x).toBe(CHART.width - CHART.right);
    expect(g.trainingPoints[1].x).toBeCloseTo((CHART.left + CHART.width - CHART.right) / 2, 5);
  });

  it('puts a higher loss higher on the screen and the axis starts at 0', () => {
    const g = chartGeometry(points, 3.33, 100);
    expect(g.trainingPoints[0].y).toBeLessThan(g.trainingPoints[2].y);
    expect(g.yTicks[0].value).toBe(0);
    expect(g.yTicks[0].position).toBe(g.plot.bottom);
    expect(g.yMax).toBeGreaterThanOrEqual(3.4);
    expect(g.yTicks.at(-1)!.value).toBe(g.yMax);
  });

  it('places the reference line at the uniform-guess loss, or none', () => {
    const g = chartGeometry(points, 3, 100);
    const tick = g.yTicks.find((t) => t.value === 3)!;
    expect(g.referenceY).toBeCloseTo(tick.position, 5);
    expect(chartGeometry(points, null, 100).referenceY).toBeNull();
  });

  it('uses the total steps for the horizontal axis, so a short run fills part of it', () => {
    const g = chartGeometry([points[0], points[1]], 3.33, 100);
    expect(g.xMax).toBe(100);
    expect(g.trainingPoints[1].x).toBeLessThan(CHART.width - CHART.right);
    expect(g.xTicks.map((t) => t.value)).toEqual([0, 25, 50, 75, 100]);
  });

  it('copes with no points', () => {
    const g = chartGeometry([], null, 0);
    expect(g.training).toBe('');
    expect(g.xMax).toBe(1);
    expect(g.yTicks.length).toBeGreaterThan(1);
  });

  for (const loss of [1000, 1e20, Number.MAX_VALUE]) {
    it(`bounds axis work for a reported loss of ${loss} without changing the data`, () => {
      const points = [{ step: 1, training: loss, validation: 0.000001 }];
      const g = chartGeometry(points, null, 10);
      expect(g.yTicks.length).toBeLessThanOrEqual(9);
      expect(g.yTicks[0].value).toBe(0);
      expect(g.yTicks.at(-1)!.value).toBe(g.yMax);
      expect(g.yTicks.every(t => Number.isFinite(t.value) && Number.isFinite(t.position))).toBeTrue();
      expect(g.trainingPoints[0].y).toBe(g.plot.top);
      expect(points[0].training).toBe(loss);
    });
  }

  it('writes the lines as polyline point lists', () => {
    const g = chartGeometry(points, 3.33, 100);
    expect(g.training.split(' ').length).toBe(3);
    expect(g.validation.split(' ').length).toBe(3);
  });
});

describe('describeLoss', () => {
  it('handles no points and a single point', () => {
    expect(describeLoss([], null)).toBe('No loss values yet.');
    const one = describeLoss([{ step: 0, training: 3.3, validation: 3.4 }], 3.33);
    expect(one).toContain('training loss 3.3000');
    expect(one).toContain('uniform guess has loss 3.3300');
    expect(one).not.toContain('Lowest');
  });

  it('gives the first value, the lowest validation loss with its step and the gap', () => {
    const text = describeLoss(
      [
        { step: 0, training: 3.3, validation: 3.4 },
        { step: 100, training: 1.5, validation: 1.6 },
        { step: 200, training: 1.2, validation: 1.62 },
      ],
      null,
    );
    expect(text).toContain('At step 0 they were 3.3000 and 3.4000');
    expect(text).toContain('Lowest validation loss 1.6000 at step 100');
    expect(text).toContain('Validation is above training by 0.4200');
  });

  it('says when validation is below or about equal to training', () => {
    expect(describeLoss([{ step: 1, training: 2, validation: 1.9 }], null)).toContain('below training by 0.1000');
    expect(describeLoss([{ step: 1, training: 2, validation: 2.001 }], null)).toContain('about equal');
  });
});
