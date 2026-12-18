import { hubMessage, missingMethod } from './training.service';

describe('hubMessage', () => {
  it('keeps the server text of a hub exception', () => {
    expect(
      hubMessage(
        new Error(
          "An unexpected error occurred invoking 'Train' on the server. HubException: steps must be a whole number from 1 to 20000.",
        ),
      ),
    ).toBe('steps must be a whole number from 1 to 20000.');
  });

  it('keeps a plain message and falls back when there is none', () => {
    expect(hubMessage(new Error('A training run is already in progress.'))).toBe(
      'A training run is already in progress.',
    );
    expect(hubMessage(undefined)).toBe('Training failed.');
  });
});

describe('missingMethod', () => {
  it('explains an older server without TrainLive and ignores other errors', () => {
    expect(
      missingMethod(new Error("An unexpected error occurred invoking 'TrainLive' on the server. Method does not exist.")),
    ).toContain('does not support live training reports');
    expect(missingMethod(new Error('A training run is already in progress.'))).toBeNull();
  });
});
