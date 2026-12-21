args <- commandArgs(trailingOnly=TRUE)
library(foreach); library(iterators); library(randomForest); library(ranger)
# Explicit v8 configuration patch: unordered categorical factors use deterministic
# level order rather than multiclass PCA ordering. Author algorithm otherwise unchanged.
source_text <- readLines(args[1])
source_text <- gsub('respect.unordered.factors = "order"', 'respect.unordered.factors = "ignore"', source_text, fixed=TRUE)
eval(parse(text=source_text))
cat('v8 CONFIG: ranger respect.unordered.factors=ignore; seed=20261210\n')
x <- read.csv(args[2], stringsAsFactors=FALSE, check.names=FALSE, na.strings='__missing_v7__', colClasses='character')
kinds <- read.csv(args[3], stringsAsFactors=FALSE)
for (c in names(x)) {
  if (kinds$kind[match(c,kinds$column)]=='numeric') x[[c]] <- as.numeric(x[[c]]) else x[[c]] <- factor(x[[c]])
}
set.seed(20261210)
if (!anyNA(x)) { write.csv(x,args[4],row.names=FALSE,na='__missing_v7__'); quit(status=0) }
r <- missForest(x,maxiter=10,ntree=100,verbose=TRUE,parallelize='no',num.threads=1,backend='ranger',xtrue=NA)
write.csv(r$ximp,args[4],row.names=FALSE,na='__missing_v7__')
saveRDS(r,paste0(args[4],'.rds'))
print(r$OOBerror)
print(sessionInfo())
