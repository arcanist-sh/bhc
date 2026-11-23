-- STM in one thread: every structure of the stm API, retry/orElse, and
-- rollback of writes on exceptions and abandoned alternatives.
import Control.Applicative ((<|>))
import Control.Concurrent.STM
import Control.Concurrent.STM.TSem
import Control.Exception

-- Alternative: the first branch retries, so the second runs.
bigOrAlt :: TVar Int -> STM String
bigOrAlt tv = (readTVar tv >>= check . (> 100) >> return "first") <|> return "alt"

main :: IO ()
main = do
  tv <- newTVarIO (0 :: Int)
  atomically $ modifyTVar' tv (+ 5)
  atomically $ modifyTVar tv (* 2)
  readTVarIO tv >>= print
  old <- atomically $ swapTVar tv 1
  print old
  r <- atomically $ stateTVar tv (\s -> (s * 100, s + 1))
  print r
  readTVarIO tv >>= print

  -- orElse undoes the writes of the branch that retried.
  s <- atomically $ (writeTVar tv 99 >> retry) `orElse` return "second"
  putStrLn s
  readTVarIO tv >>= print
  s2 <- atomically (bigOrAlt tv)
  putStrLn s2

  -- An exception undoes the transaction's writes and keeps its type.
  e <- try (atomically (writeTVar tv 50 >> readTVar tv >>= \n -> if n > 0 then error "boom" else return ())) :: IO (Either ErrorCall ())
  putStrLn (either (const "caught ErrorCall") (const "none") e)
  readTVarIO tv >>= print

  -- TMVar
  m <- newEmptyTMVarIO
  atomically $ putTMVar m 'x'
  full <- atomically $ tryPutTMVar m 'y'
  print full
  atomically (takeTMVar m) >>= print
  atomically (isEmptyTMVar m) >>= print
  atomically (tryTakeTMVar m) >>= print

  -- TQueue
  q <- newTQueueIO
  atomically $ mapM_ (writeTQueue q) [1 .. 5 :: Int]
  a <- atomically $ readTQueue q
  atomically $ unGetTQueue q 0
  p <- atomically $ peekTQueue q
  rest <- atomically $ flushTQueue q
  print (a, p, rest)
  atomically (tryReadTQueue q) >>= print

  -- TBQueue
  bq <- newTBQueueIO 2
  atomically $ writeTBQueue bq "a" >> writeTBQueue bq "b"
  fullB <- atomically $ isFullTBQueue bq
  wrote <- atomically $ (writeTBQueue bq "c" >> return True) `orElse` return False
  len <- atomically $ lengthTBQueue bq
  print (fullB, wrote, len, capacityTBQueue bq)
  atomically (flushTBQueue bq) >>= print

  -- TChan, with a duplicate reader
  c <- newTChanIO
  d <- atomically $ dupTChan c
  atomically $ writeTChan c 'p' >> writeTChan c 'q'
  x1 <- atomically $ readTChan c
  y1 <- atomically $ readTChan d
  y2 <- atomically $ readTChan d
  atomically (tryReadTChan d) >>= print
  print [x1, y1, y2]

  -- TSem
  sem <- atomically $ newTSem 1
  atomically $ waitTSem sem
  got <- atomically $ (waitTSem sem >> return "got") `orElse` return "busy"
  atomically $ signalTSem sem
  got2 <- atomically $ (waitTSem sem >> return "got") `orElse` return "busy"
  putStrLn (got ++ " " ++ got2)

  t2 <- newTVarIO (0 :: Int)
  print (tv == tv, tv == t2)
