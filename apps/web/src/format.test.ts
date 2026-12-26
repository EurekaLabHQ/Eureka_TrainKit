import { describe, expect, it } from 'vitest';
import { formatBytes, formatValue } from './format';

describe('formatValue', () => {
  it('preserves scalar and structured API values', () => {
    expect(formatValue(0.75)).toBe('0.75');
    expect(formatValue({ accuracy: 1 })).toBe('{"accuracy":1}');
    expect(formatValue(null)).toBe('-');
  });

  it('formats byte counts without changing the source value', () => {
    expect(formatBytes(2048)).toBe('2.0 KB');
  });
});
