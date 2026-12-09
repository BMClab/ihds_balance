# Check how R readers handle the IHDS interop test files.
#
# Usage, from the folder holding the files written by make_files.py (default data/interop/):
#
#     Rscript check_readers.R            # or source("check_readers.R") in R or RStudio
#
# Uses whichever of arrow, nanoparquet and duckdb (with DBI) are installed:
#     install.packages(c("arrow", "nanoparquet", "duckdb", "DBI"))
# For each reader and file it prints the R type of the signal columns and how many of the 108,000
# signal values are identical to the exact reference (expected.f64). Please send back the whole output.

# Exact reference: raw float64 values (a text file could be misparsed by one ulp).
signal_cols <- strsplit(readLines("expected.csv", n = 1), ",")[[1]][-1]
expected <- matrix(readBin("expected.f64", "double", n = file.size("expected.f64") / 8, size = 8, endian = "little"),
                   ncol = length(signal_cols), byrow = TRUE)
results <- list()

report <- function(reader, file, read) {
  row <- tryCatch({
    df <- as.data.frame(read())
    types <- unique(vapply(df[signal_cols], function(x) paste(class(x), collapse = "/"), ""))
    values <- vapply(signal_cols, function(c) as.numeric(df[[c]]), numeric(nrow(df)))
    same <- sum(values == expected, na.rm = TRUE)
    worst <- max(abs(values - expected), na.rm = TRUE)
    data.frame(reader, file, status = "ok", r_type = paste(types, collapse = ","),
               identical = sprintf("%d of %d", same, length(values)), max_abs_diff = signif(worst, 3))
  }, error = function(e) data.frame(reader, file, status = paste("ERROR:", conditionMessage(e)),
                                    r_type = "", identical = "", max_abs_diff = NA))
  results[[length(results) + 1]] <<- row
}

parquet_files <- c("signals_float64_v1.parquet", "signals_float64_v1_snappy.parquet", "signals_float64_v2.parquet",
                   "signals_decimal_v1.parquet", "signals_decimal_v2.parquet")
have <- function(pkg) requireNamespace(pkg, quietly = TRUE)

if (have("arrow")) for (f in parquet_files) report(paste("arrow", packageVersion("arrow")), f,
                                                   function() arrow::read_parquet(f))
if (have("nanoparquet")) for (f in parquet_files) report(paste("nanoparquet", packageVersion("nanoparquet")), f,
                                                         function() nanoparquet::read_parquet(f))
if (have("duckdb") && have("DBI")) {
  con <- DBI::dbConnect(duckdb::duckdb())
  label <- paste("duckdb", packageVersion("duckdb"))
  for (f in parquet_files) report(label, f, function() DBI::dbGetQuery(con, sprintf(
    "SELECT * FROM read_parquet('%s') ORDER BY trial, time", f)))
  DBI::dbDisconnect(con, shutdown = TRUE)
  for (f in c("sample_v1.duckdb", "sample.duckdb")) report(label, f, function() {
    db <- DBI::dbConnect(duckdb::duckdb(), dbdir = f, read_only = TRUE)
    on.exit(DBI::dbDisconnect(db, shutdown = TRUE))
    DBI::dbGetQuery(db, "SELECT * FROM signals ORDER BY trial, time")
  })
}

out <- do.call(rbind, results)
print(out, right = FALSE, row.names = FALSE)

cat("\nMetadata table (trials.parquet), R type of each column:\n")
for (reader in c("arrow", "nanoparquet")) if (have(reader)) {
  df <- tryCatch(as.data.frame(getExportedValue(reader, "read_parquet")("trials.parquet")),
                 error = function(e) { cat(reader, "ERROR:", conditionMessage(e), "\n"); NULL })
  if (!is.null(df)) cat(reader, ":", paste(names(table(vapply(df, function(x) class(x)[1], ""))),
                                           table(vapply(df, function(x) class(x)[1], "")), collapse = ", "), "\n")
}
cat("\n", R.version.string, "on", R.version$platform, "\n")
