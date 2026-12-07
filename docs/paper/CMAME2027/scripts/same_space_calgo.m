% Run via multifrequency_ablation.py with the original CALGO 1020 Src path.
args = argv();
addpath(args{1});
addpath(args{4});
load(args{2});
z = z(:).';
nodes = nodes(:).';
P = TB_patch_tcheb(numel(nodes)-1, [0,1], 1i * omega(:).');
assert(P.n == numel(nodes) && P.W(1,4) == 8);
W = TB_evaluation_all(P, nodes).';
B = TB_evaluation_all(P, z).';
D = TB_differentiation_all(P, 1, z).';
save('-mat7-binary', args{3}, 'W', 'B', 'D');
