import test from "node:test";
import assert from "node:assert";
import { createNet, features, forward, makeData, train } from "./nn.mjs";

const seeded = (s = 7) => () => ((s = (s * 16807) % 2147483647) / 2147483647);

for (const kind of ["circle", "xor", "spiral"]) {
  test(`learns the ${kind} data`, () => {
    const random = seeded();
    const net = createNet([7, 10, 10, 1], random);
    const data = makeData(kind, 220, random);
    for (let e = 0; e < 1200; e++) for (const d of data) train(net, features(d.x, d.y), d.label);
    const right = data.filter((d) => (forward(net, features(d.x, d.y)).at(-1)[0] > 0.5 ? 1 : 0) === d.label).length;
    assert.ok(right / data.length > 0.9, `accuracy ${right / data.length}`);
  });
}
