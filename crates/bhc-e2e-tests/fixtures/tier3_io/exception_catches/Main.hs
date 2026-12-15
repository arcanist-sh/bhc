-- Control.Exception's catches and Handler: the first handler of a matching
-- type runs; an exception none matches is rethrown.
{-# LANGUAGE ScopedTypeVariables #-}
import qualified Control.Exception as E
import Control.Exception (Exception, throwIO, ArithException, evaluate)

data Boom = Boom String deriving Show
instance Exception Boom

data Bang = Bang deriving Show
instance Exception Bang

run :: IO String -> IO String
run io = io `E.catches`
  [ E.Handler (\(ex :: ArithException) -> return ("arith " ++ show ex))
  , E.Handler (\(Boom s) -> return ("boom " ++ s)) ]

main :: IO ()
main = do
  run (throwIO (Boom "x") >> return "none") >>= putStrLn
  run (evaluate (1 `div` (0 :: Int)) >> return "none") >>= putStrLn
  run (return "fine") >>= putStrLn
  r <- E.try (run (throwIO Bang >> return "none"))
  case r of
    Left Bang -> putStrLn "rethrown"
    Right s -> putStrLn s
