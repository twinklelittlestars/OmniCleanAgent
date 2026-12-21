# Keep the experiment's ranger version independent of the system R library.
lib <- Sys.getenv("R_LIBS_USER")
if (!nzchar(lib)) stop("Set R_LIBS_USER to a writable directory")
dir.create(lib, recursive=TRUE, showWarnings=FALSE)
.libPaths(c(lib, .libPaths()))
versions <- c(iterators="1.0.12", foreach="1.4.8", randomForest="4.6-14", ranger="0.18.0")
options(repos=c(CRAN="https://cloud.r-project.org"))
for (pkg in c("Rcpp", "RcppEigen", "Matrix")) {
  if (!requireNamespace(pkg, quietly=TRUE)) install.packages(pkg, lib=lib)
}
for (pkg in names(versions)) {
  version <- package_version(versions[[pkg]])
  if (!nzchar(find.package(pkg, quiet=TRUE)) || packageVersion(pkg)!=version) {
    if (!requireNamespace("remotes", quietly=TRUE)) install.packages("remotes", lib=lib)
    remotes::install_version(pkg, versions[[pkg]], lib=lib, upgrade="never")
  }
  stopifnot(packageVersion(pkg) == version)
  message(pkg, " ", version)
}
