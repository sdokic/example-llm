import { TestBed } from '@angular/core/testing';
import { VOCAB } from '../testing/fixtures';
import { ProbabilityCompare } from './probability-compare';

describe('ProbabilityCompare', () => {
  it('shows a row per token with both values, the difference and the top token of each side', async () => {
    await TestBed.configureTestingModule({ imports: [ProbabilityCompare] }).compileComponents();
    const fixture = TestBed.createComponent(ProbabilityCompare);
    fixture.componentRef.setInput('baseline', [0.1, 0.2, 0.3, 0.4]);
    fixture.componentRef.setInput('modified', [0.4, 0.3, 0.2, 0.1]);
    fixture.componentRef.setInput('vocabulary', VOCAB);
    fixture.componentRef.setInput('position', 3);
    fixture.detectChanges();
    const el = fixture.nativeElement as HTMLElement;

    const rows = Array.from(el.querySelectorAll('li'));
    expect(rows.length).toBe(4);
    expect(rows[0].getAttribute('aria-label')).toContain("Token .: without changes 0.4, with changes 0.1");
    expect(rows[0].getAttribute('aria-label')).toContain('difference −0.3000');
    expect(rows[3].querySelector('.cmp-diff')!.textContent!.trim()).toBe('+0.3000');
    expect(rows[3].querySelector('.cmp-diff')!.classList).toContain('diff-up');
    expect(rows[0].querySelector('.cmp-diff')!.classList).toContain('diff-down');
    expect(el.textContent).toContain('After position 3');
    expect(el.querySelector('p strong')!.textContent).toBe('.'); // top without changes
    expect(el.querySelectorAll('p strong')[1].textContent).toBe('a'); // top with changes
  });
});
