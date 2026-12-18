// Contrast of the colors this app relies on, computed from the real CSS custom properties in both themes.
// Text needs 4.5:1; borders and the focus ring need 3:1 (same rules as the teaching app).

function channel(v: number): number {
  const c = v / 255;
  return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}

function luminance([r, g, b]: number[]): number {
  return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b);
}

function ratio(a: number[], b: number[]): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

/** Resolves any CSS color to rgb by letting the browser paint it on a probe element. */
function rgb(host: HTMLElement, property: 'color' | 'backgroundColor', value: string): number[] {
  const probe = document.createElement('span');
  probe.style[property] = value;
  host.appendChild(probe);
  const computed = getComputedStyle(probe)[property];
  host.removeChild(probe);
  return (computed.match(/[\d.]+/g) ?? []).slice(0, 3).map(Number);
}

describe('theme contrast', () => {
  for (const theme of ['light', 'dark']) {
    describe(theme, () => {
      let host: HTMLElement;

      beforeEach(() => {
        host = document.createElement('div');
        host.setAttribute('data-bs-theme', theme);
        host.style.backgroundColor = 'var(--bs-body-bg)';
        document.body.appendChild(host);
      });

      afterEach(() => host.remove());

      const css = (name: string) => getComputedStyle(host).getPropertyValue(name).trim();
      const bg = () => rgb(host, 'backgroundColor', css('--bs-body-bg'));

      it('body and secondary text reach 4.5:1', () => {
        expect(ratio(rgb(host, 'color', css('--bs-body-color')), bg())).toBeGreaterThanOrEqual(4.5);
        expect(ratio(rgb(host, 'color', css('--bs-secondary-color')), bg())).toBeGreaterThanOrEqual(4.5);
      });

      it('the story borders and the focus ring reach 3:1', () => {
        for (const name of ['--st-prompt-border', '--st-story-border', '--st-focus']) {
          expect(css(name)).not.toBe('');
          expect(ratio(rgb(host, 'color', css(name)), bg()))
            .withContext(`${name} in ${theme}`)
            .toBeGreaterThanOrEqual(3);
        }
      });

      it('error text reaches 4.5:1', () => {
        expect(ratio(rgb(host, 'color', css('--bs-danger-text-emphasis')), bg())).toBeGreaterThanOrEqual(4.5);
      });
    });
  }
});
