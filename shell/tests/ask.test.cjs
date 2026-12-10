// Run with node --test shell/tests/*.test.cjs. No browser or model needed.
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { test } = require('node:test');
const vm = require('node:vm');

const source = readFileSync(join(__dirname, '../ui/ask.js'), 'utf8');
const start = source.indexOf('function normalizeCitations');
const end = source.indexOf('\nfunction openSource', start);
assert.notEqual(start, -1);
assert.notEqual(end, -1);
const normalizeCitations = vm.runInNewContext(`${source.slice(start, end)}; normalizeCitations`, {});

test('ask: small-model citation noise is normalized', () => {
  assert.equal(normalizeCitations('47.6 伏来自[1]。 [1]', 1), '47.6 伏来自[1]。');
  assert.equal(normalizeCitations('[1] The calibration voltage is 47.6 volts. [1] [1]', 1),
    'The calibration voltage is 47.6 volts. [1]');
  assert.equal(normalizeCitations('[2] The answer is ready.', 2), 'The answer is ready. [2]');
  assert.equal(normalizeCitations('One [1] two [2][1] three', 2), 'One [1] two [2] three');
  assert.equal(normalizeCitations('Unknown [9] stays', 2), 'Unknown [9] stays');
  assert.equal(normalizeCitations('资料中没有相关信息。[1]', 1), '资料中没有相关信息。');
});
