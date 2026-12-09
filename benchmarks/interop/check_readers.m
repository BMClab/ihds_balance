% Check how MATLAB reads the IHDS interop test files.
%
% Usage: cd to the folder holding the files written by make_files.py (default data/interop/),
% copy this file there or add its folder to the path, then run:
%
%     check_readers
%
% Needs parquetread (MATLAB R2019a or later; no toolbox). The DuckDB parts are optional:
% Database Toolbox's duckdb interface (R2026a or later), MATLAB's Python interface (pyenv) with
% the duckdb Python package, and the standalone duckdb CLI executable on PATH (no toolbox or
% Python; uses readtable/table2array, so requires MATLAB R2013b or later). Each is skipped with
% an error or notice line if unavailable.
% For each file it prints the MATLAB class of the signal columns and how many of the 108,000
% signal values are identical to the exact reference (expected.f64). Please send back the whole output.

% Exact reference: raw float64 values, 9 per row (a text file could be misparsed by one ulp).
fid = fopen('expected.f64', 'r', 'ieee-le');
E = fread(fid, [9 Inf], 'double')';
fclose(fid);
fprintf('%s\n\n', version);

files = {'signals_float64_v1', 'signals_float64_v1_snappy', 'signals_float64_v2', 'signals_decimal_v1', 'signals_decimal_v2'};
for i = 1:numel(files)
    f = files{i};
    try
        T = parquetread([f '.parquet']);
        X = T(:, 2:end);
        classes = unique(varfun(@class, X, 'OutputFormat', 'cell'));
        V = double(table2array(X));
        fprintf('parquetread %-28s ok    class %-10s identical %d of %d  max abs diff %.3g\n', ...
            [f '.parquet'], strjoin(classes, ','), nnz(V == E), numel(E), max(abs(V(:) - E(:))));
    catch err
        fprintf('parquetread %-28s ERROR %s\n', [f '.parquet'], err.message);
    end
end

try
    T = parquetread('trials.parquet');
    [g, names] = findgroups(varfun(@class, T, 'OutputFormat', 'cell'));
    counts = accumarray(g(:), 1);
    parts = arrayfun(@(k) sprintf('%s %d', names{k}, counts(k)), 1:numel(names), 'UniformOutput', false);
    fprintf('\nparquetread trials.parquet: %s\n', strjoin(parts, ', '));
catch err
    fprintf('\nparquetread trials.parquet ERROR %s\n', err.message);
end

% Optional: DuckDB files and Parquet through Database Toolbox (R2026a or later).
dbFiles = {'sample_v1.duckdb', 'sample.duckdb'};
for i = 1:numel(dbFiles)
    f = dbFiles{i};
    try
        conn = duckdb(f, 'ReadOnly', true);
        T = fetch(conn, 'SELECT * FROM signals ORDER BY trial, time');
        close(conn);
        V = double(table2array(T(:, 2:end)));
        fprintf('Database Toolbox duckdb %-18s ok    identical %d of %d\n', f, nnz(V == E), numel(E));
    catch err
        fprintf('Database Toolbox duckdb %-18s ERROR %s\n', f, err.message);
    end
end
try
    conn = duckdb();
    T = fetch(conn, 'SELECT * EXCLUDE (trial) FROM read_parquet(''signals_decimal_v2.parquet'') ORDER BY trial, time');
    close(conn);
    V = double(table2array(T));
    fprintf('Database Toolbox duckdb read_parquet(decimal_v2)  ok    class %s  identical %d of %d\n', class(T{:, 1}), nnz(V == E), numel(E));
catch err
    fprintf('Database Toolbox duckdb read_parquet(decimal_v2)  ERROR %s\n', err.message);
end

% Optional: DuckDB database files through MATLAB's Python interface.
for i = 1:numel(dbFiles)
    f = dbFiles{i};
    try
        con = py.duckdb.connect(f, pyargs('read_only', true));
        names = cellfun(@char, cell(con.sql('SELECT * FROM signals LIMIT 0').columns), 'UniformOutput', false);
        V = zeros(size(E));
        for k = 2:numel(names)
            col = con.sql(['SELECT "' names{k} '" FROM signals ORDER BY trial, time']).fetchnumpy();
            V(:, k - 1) = double(col.get(names{k}));
        end
        con.close();
        fprintf('duckdb %s (Python interface) %-18s ok    identical %d of %d\n', ...
            char(py.getattr(py.importlib.import_module('duckdb'), '__version__')), f, nnz(V == E), numel(E));
    catch err
        fprintf('duckdb (Python interface) %-18s ERROR %s\n', f, err.message);
    end
end

% Optional: standalone DuckDB CLI via system() (no toolbox or Python; works on any MATLAB version).
[cliStatus, cliVer] = system('duckdb --version');
if cliStatus ~= 0
    fprintf('\nduckdb CLI not found on PATH: skipping CLI checks.\n');
else
    cliVer = strtrim(cliVer);
    useParquet = exist('parquetread', 'file') ~= 0;
    cliCases = {
        'signals_float64_v1.parquet', '', 'read_parquet(''signals_float64_v1.parquet'')';
        'signals_decimal_v2.parquet', '', 'read_parquet(''signals_decimal_v2.parquet'')';
        'sample.duckdb', 'ATTACH ''sample.duckdb'' AS db (READ_ONLY);', 'db.signals';
    };
    fprintf('\n');
    for k = 1:size(cliCases, 1)
        label = cliCases{k, 1};
        setup = cliCases{k, 2};
        src = cliCases{k, 3};
        tmpSql = [tempname '.sql'];
        if useParquet
            tmpOut = [tempname '.parquet'];
            copyOpts = '(FORMAT parquet, COMPRESSION uncompressed, PARQUET_VERSION v1)';
            via = 'parquet';
        else
            tmpOut = [tempname '.csv'];
            copyOpts = '(HEADER, DELIMITER '','')';
            via = 'csv';
        end
        try
            outSqlPath = strrep(strrep(tmpOut, '\', '/'), '''', '''''');
            sqlText = sprintf('%s\nCOPY (SELECT COLUMNS(* EXCLUDE (trial))::DOUBLE FROM %s ORDER BY trial, time) TO ''%s'' %s;\n', ...
                setup, src, outSqlPath, copyOpts);
            fid = fopen(tmpSql, 'w');
            fprintf(fid, '%s', sqlText);
            fclose(fid);
            [rc, msg] = system(sprintf('duckdb -bail -f "%s"', tmpSql));
            if rc ~= 0
                error('%s', strtrim(msg));
            end
            if useParquet
                V = double(table2array(parquetread(tmpOut)));
            else
                V = double(table2array(readtable(tmpOut)));
            end
            fprintf('duckdb CLI (%s, via %s) %-28s ok    identical %d of %d  max abs diff %.3g\n', ...
                cliVer, via, label, nnz(V == E), numel(E), max(abs(V(:) - E(:))));
        catch err
            fprintf('duckdb CLI (%s) %-28s ERROR %s\n', cliVer, label, err.message);
        end
        if exist(tmpSql, 'file'), delete(tmpSql); end
        if exist(tmpOut, 'file'), delete(tmpOut); end
    end

    % Metadata table via DuckDB CLI.
    tmpSql = [tempname '.sql'];
    if useParquet
        tmpOut = [tempname '.parquet'];
        copyOpts = '(FORMAT parquet, COMPRESSION uncompressed, PARQUET_VERSION v1)';
        via = 'parquet';
    else
        tmpOut = [tempname '.csv'];
        copyOpts = '(HEADER, DELIMITER '','')';
        via = 'csv';
    end
    try
        outSqlPath = strrep(strrep(tmpOut, '\', '/'), '''', '''''');
        sqlText = sprintf('COPY (SELECT * FROM read_parquet(''trials.parquet'')) TO ''%s'' %s;\n', outSqlPath, copyOpts);
        fid = fopen(tmpSql, 'w');
        fprintf(fid, '%s', sqlText);
        fclose(fid);
        [rc, msg] = system(sprintf('duckdb -bail -f "%s"', tmpSql));
        if rc ~= 0
            error('%s', strtrim(msg));
        end
        if useParquet
            T = parquetread(tmpOut);
        else
            T = readtable(tmpOut);
        end
        fprintf('duckdb CLI (%s, via %s) trials.parquet               ok    %d rows x %d cols\n', ...
            cliVer, via, height(T), width(T));
    catch err
        fprintf('duckdb CLI (%s) trials.parquet               ERROR %s\n', cliVer, err.message);
    end
    if exist(tmpSql, 'file'), delete(tmpSql); end
    if exist(tmpOut, 'file'), delete(tmpOut); end
end
