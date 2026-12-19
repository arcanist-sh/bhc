module Main where
import qualified Control.Exception as E
import Control.Exception (SomeException)

pa, pb :: Int -> String
(pa, pb) = (mk "Peeked", mk "Popped")
  where
    mk x n = x ++ show n

one :: [Int -> IO Int] -> IO ()
one xs = mapM_ (\x -> try (x 1) >> return ()) xs
  where
    try :: IO a -> IO (Either SomeException a)
    try = E.try

two :: [Int -> IO ()] -> IO [Maybe SomeException]
two xs = mapM (\x -> try (x 2)) xs
  where
    try :: IO () -> IO (Maybe SomeException)
    try io = fmap (either Just (\() -> Nothing)) (E.try io)

main :: IO ()
main = do
  putStrLn (pa 1 ++ pb 2)
  one [\n -> return n, \_ -> E.throwIO (userError "x")]
  r <- two [\_ -> return (), \_ -> E.throwIO (userError "boom")]
  print (map (fmap show) r)
