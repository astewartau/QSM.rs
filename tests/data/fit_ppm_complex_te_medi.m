function fit_ppm_complex_te_medi(d)
% MATLAB side of scripts/fit_ppm_complex_te_medi_fixture.py (see there): reads d/case<k>_in.bin, runs
% the MEDI toolbox's Fit_ppm_complex_TE (and Fit_ppm_complex) and writes d/case<k>_out.bin:
% p1, dp1, relres, p0 (double volumes), iter, a flag (1 for evenly spaced echoes) and, with the
% flag, Fit_ppm_complex's p1, dp1, relres, p0.
ncases = str2double(fileread(fullfile(d, 'ncases.txt')));
for k = 0:ncases-1
    f = fopen(fullfile(d, sprintf('case%d_in.bin', k)), 'r', 'ieee-le');
    hdr = fread(f, 4, 'uint32')';
    dims = hdr(1:3); ne = hdr(4); n = prod(dims);
    TE = fread(f, ne, 'double')';
    iField = zeros([dims ne]);
    for e = 1:ne
        mag = reshape(fread(f, n, 'double'), dims);
        ph = reshape(fread(f, n, 'double'), dims);
        iField(:, :, :, e) = mag .* exp(1i * ph);
    end
    fclose(f);
    [p1, dp1, relres, p0, iter] = Fit_ppm_complex_TE(iField, TE);
    even = all(abs(diff(diff(TE))) < 1e-12);
    o = fopen(fullfile(d, sprintf('case%d_out.bin', k)), 'w', 'ieee-le');
    fwrite(o, [p1(:); dp1(:); relres(:); p0(:); iter; double(even)], 'double');
    if even
        [q1, dq1, qrelres, q0] = Fit_ppm_complex(iField);
        fwrite(o, [q1(:); dq1(:); qrelres(:); q0(:)], 'double');
    end
    fclose(o);
    fprintf('case %d: %d echoes, %d iterations, even %d\n', k, ne, iter, even);
end
end
