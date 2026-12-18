import { ComponentFixture, TestBed } from '@angular/core/testing';
import { LABEL_HEIGHT } from './layout';
import { ParamCanvas } from './param-canvas';

describe('ParamCanvas', () => {
  let fixture: ComponentFixture<ParamCanvas>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({ imports: [ParamCanvas] }).compileComponents();
    fixture = TestBed.createComponent(ParamCanvas);
    fixture.componentRef.setInput('values', new Float32Array([0.1, -0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1, 1]));
    fixture.componentRef.setInput('tensors', [
      { name: 'tok_emb', shape: [4, 2], offset: 0 },
      { name: 'ln_f.gain', shape: [2], offset: 8 },
    ]);
    fixture.detectChanges();
  });

  it('emits the tensor name and the index inside the tensor when a cell is clicked', () => {
    const emitted: { tensor: string; index: number }[] = [];
    fixture.componentInstance.cellSelect.subscribe((e) => emitted.push(e));
    const canvas = fixture.nativeElement.querySelector('canvas') as HTMLCanvasElement;
    const rect = canvas.getBoundingClientRect();
    // The first block starts at x = 0 and its grid starts below the label. Cell (row 1, col 1) of tok_emb.
    canvas.dispatchEvent(
      new MouseEvent('click', { clientX: rect.left + 14 + 3, clientY: rect.top + LABEL_HEIGHT + 14 + 3 }),
    );
    expect(emitted).toEqual([{ tensor: 'tok_emb', index: 3 }]);
  });

  it('does not emit for a click on empty space', () => {
    const emitted: unknown[] = [];
    fixture.componentInstance.cellSelect.subscribe((e) => emitted.push(e));
    const canvas = fixture.nativeElement.querySelector('canvas') as HTMLCanvasElement;
    const rect = canvas.getBoundingClientRect();
    canvas.dispatchEvent(new MouseEvent('click', { clientX: rect.left + 5000, clientY: rect.top + 5 }));
    expect(emitted).toEqual([]);
  });

  it('accepts modified cells without error', () => {
    fixture.componentRef.setInput('modified', new Set([3, 9]));
    expect(() => fixture.detectChanges()).not.toThrow();
  });

  describe('keyboard', () => {
    const canvasEl = () => fixture.nativeElement.querySelector('canvas') as HTMLCanvasElement;
    const key = (k: string, init: KeyboardEventInit = {}) => {
      const e = new KeyboardEvent('keydown', { key: k, cancelable: true, bubbles: true, ...init });
      canvasEl().dispatchEvent(e);
      return e;
    };
    const up = (k: string) => canvasEl().dispatchEvent(new KeyboardEvent('keyup', { key: k }));
    const text = (id: string) => fixture.nativeElement.querySelector(`[data-testid=${id}]`)?.textContent ?? '';

    it('moves focus without selecting, then Enter selects the focused parameter once', () => {
      const emitted: { tensor: string; index: number }[] = [];
      fixture.componentInstance.cellSelect.subscribe((e) => emitted.push(e));
      key('End');
      key('ArrowLeft');
      expect(emitted).toEqual([]);
      key('Enter');
      key('Enter', { repeat: true });
      expect(emitted).toEqual([{ tensor: 'ln_f.gain', index: 0 }]);
      up('Enter');
      key('Enter');
      expect(emitted.length).toBe(2);
    });

    it('Space selects and prevents page scrolling; Tab and other keys are not captured', () => {
      const emitted: unknown[] = [];
      fixture.componentInstance.cellSelect.subscribe((e) => emitted.push(e));
      expect(key(' ').defaultPrevented).toBeTrue();
      expect(emitted.length).toBe(1);
      expect(key('Tab').defaultPrevented).toBeFalse();
      expect(key('a').defaultPrevented).toBeFalse();
      expect(key('Enter', { ctrlKey: true }).defaultPrevented).toBeFalse();
    });

    it('describes the keyboard-focused cell and is not replaced by hover', () => {
      key('ArrowRight');
      const rect = canvasEl().getBoundingClientRect();
      canvasEl().dispatchEvent(
        new MouseEvent('mousemove', { clientX: rect.left + 14 + 3, clientY: rect.top + LABEL_HEIGHT + 14 + 3 }),
      );
      fixture.detectChanges();
      expect(text('canvas-focus')).toContain('tok_emb, index 1, row 0, column 1, value -0.2');
      expect(text('canvas-hover')).toContain('index 3');
    });

    it('does not select when the map is inspection-only', () => {
      fixture.componentRef.setInput('selectable', false);
      fixture.detectChanges();
      const emitted: unknown[] = [];
      fixture.componentInstance.cellSelect.subscribe((e) => emitted.push(e));
      key('Enter');
      expect(emitted).toEqual([]);
      expect(fixture.nativeElement.textContent).toContain('inspection only');
    });

    it('announces user moves but not value refreshes', () => {
      key('ArrowRight');
      fixture.detectChanges();
      const before = text('canvas-announce');
      expect(before).toContain('tok_emb, index 1');
      fixture.componentRef.setInput('values', new Float32Array([0.9, 0.9, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1, 1]));
      fixture.detectChanges();
      expect(text('canvas-announce')).toBe(before);
      expect(text('canvas-focus')).toContain('0.9');
    });

    it('keeps focus valid and ignores keys when the data becomes empty', () => {
      key('End');
      fixture.componentRef.setInput('tensors', []);
      fixture.componentRef.setInput('values', new Float32Array(0));
      fixture.detectChanges();
      const emitted: unknown[] = [];
      fixture.componentInstance.cellSelect.subscribe((e) => emitted.push(e));
      expect(() => {
        key('Enter');
        key('ArrowRight');
      }).not.toThrow();
      expect(emitted).toEqual([]);
      expect(text('canvas-focus').trim()).toBe('');
    });
  });
  describe('change mode (case 020)', () => {
    beforeEach(() => {
      fixture.componentRef.setInput('mode', 'change');
      fixture.componentRef.setInput('values', new Float32Array([0.25, -0.5, 0, 0, 0, 0, 0, 0, 0, 0]));
      fixture.componentRef.setInput('reference', new Float32Array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0]));
      fixture.detectChanges();
    });

    it('describes the signed change and both source values', () => {
      const text = fixture.nativeElement.querySelector('[data-testid="canvas-focus"]').textContent;
      expect(text).toContain('change +0.25');
      expect(text).toContain('earlier 1');
      expect(text).toContain('later 1.25');
    });

    it('shows a negative change with its minus sign', () => {
      const canvas = fixture.nativeElement.querySelector('canvas') as HTMLCanvasElement;
      canvas.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
      fixture.detectChanges();
      const text = fixture.nativeElement.querySelector('[data-testid="canvas-focus"]').textContent;
      expect(text).toContain('change -0.5');
      expect(text).toContain('later 0.5');
    });

    it('does not select when inspection-only', () => {
      fixture.componentRef.setInput('selectable', false);
      const emitted: unknown[] = [];
      fixture.componentInstance.cellSelect.subscribe((e) => emitted.push(e));
      const canvas = fixture.nativeElement.querySelector('canvas') as HTMLCanvasElement;
      canvas.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
      expect(emitted).toEqual([]);
    });

    it('accepts a per-tensor scale without error', () => {
      fixture.componentRef.setInput('scale', new Map([['tok_emb', 0.5]]));
      expect(() => fixture.detectChanges()).not.toThrow();
    });
  });
});
