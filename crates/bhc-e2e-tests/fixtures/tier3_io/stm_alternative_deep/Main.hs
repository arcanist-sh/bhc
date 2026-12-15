-- `return` as an operand of `<|>`/`mplus`/`orElse` deep in a `do` block
-- takes its monad (STM) from where it is used (#175): the hint was dropped
-- once the statement was too deep, and `return` ran as an IO action.
import Control.Applicative ((<|>))
import Control.Concurrent.STM
import Control.Monad (mplus)

main :: IO ()
main = do
  a <- atomically (retry `orElse` return "orElse")
  putStrLn a
  b <- atomically (retry `mplus` return "mplus")
  putStrLn b
  c <- atomically (retry <|> return "alt")
  putStrLn c
  tv <- newTVarIO (5 :: Int)
  d <- atomically ((readTVar tv >>= \n -> if n > 3 then retry else return n) <|> return 0)
  print d
  e <- atomically (retry <|> pure "pure")
  putStrLn e
