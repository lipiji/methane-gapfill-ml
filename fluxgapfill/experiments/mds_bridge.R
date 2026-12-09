# Official REddyProc adapter. Only the explicitly supplied window has observations.
args <- commandArgs(trailingOnly=TRUE)
suppressPackageStartupMessages(library(REddyProc))
x <- read.csv(args[1], na.strings=c("", "NA"))
result <- list()
for (id in unique(x$scene)) {
  d <- x[x$scene == id, ]
  time <- as.POSIXct(d$timestamp, tz="UTC", format="%Y-%m-%d %H:%M:%S")
  # Complete days and at least four months of NA padding; never duplicate truth.
  lo <- as.POSIXct(format(min(time)-100*86400, "%Y-%m-%d"), tz="UTC") + 1800
  hi <- as.POSIXct(format(max(time)+100*86400, "%Y-%m-%d"), tz="UTC")
  grid <- seq(lo, hi, by=1800)
  data <- data.frame(DateTime=grid, FCH4=NA_real_, Rg=NA_real_, VPD=NA_real_, Tair=NA_real_)
  indices <- match(time, grid)
  stopifnot(!anyNA(indices))
  data[indices, c("FCH4", "Rg", "VPD", "Tair")] <- d[, c("FCH4", "Rg", "VPD", "Tair")]
  proc <- sEddyProc$new(paste0("scene_", id), data, c("FCH4", "Rg", "VPD", "Tair"), DTS=48)
  proc$sMDSGapFill("FCH4", V1="Rg", T1=50, V2="VPD", T2=5, V3="Tair", T3=2.5,
                   FillAll=FALSE, isVerbose=FALSE, method="Reichstein05")
  filled <- proc$sExportResults()
  result[[length(result)+1]] <- data.frame(scene=id, row=d$row, prediction=filled$FCH4_f[indices])
}
write.csv(do.call(rbind, result), args[2], row.names=FALSE, na="")
