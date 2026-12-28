// Fills blank optional inputs. No page code here, so Node can test it.

function treeValue(tree, row) {
  let node = 0;
  while (tree.feature[node] >= 0) {
    node = row[tree.feature[node]] <= tree.threshold[node] ? tree.left[node] : tree.right[node];
  }
  return tree.value[node];
}

// Every blank starts at the median. Without an imputer that is the final value. With one, each
// blank is then re-estimated from the other 20 values, in the order and as many times as in
// training, and kept inside the accepted range. Typed values never change and nothing is random.
export function fillBlanks(model, imputer, values) {
  const isBlank = model.fields.map((f) => values[f.name] === null || values[f.name] === undefined);
  const row = model.fields.map((f, i) => (isBlank[i] ? f.median : values[f.name]));
  if (imputer) {
    for (const { variable, trees } of imputer.models) {
      const i = imputer.features.indexOf(variable);
      if (!isBlank[i]) continue;
      let sum = 0;
      for (const tree of trees) sum += treeValue(tree, row);
      row[i] = sum / trees.length;
    }
    model.fields.forEach((f, i) => {
      if (isBlank[i]) row[i] = Math.min(Math.max(row[i], f.min), f.max);
    });
  }
  return {
    values: Object.fromEntries(model.fields.map((f, i) => [f.name, row[i]])),
    replaced: model.fields.filter((_, i) => isBlank[i]).map((f) => f.name),
  };
}
