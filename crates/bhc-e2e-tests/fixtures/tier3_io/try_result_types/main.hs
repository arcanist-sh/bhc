{-# LANGUAGE ScopedTypeVariables #-}
import Control.Exception
import qualified Data.Map as M
g :: Int -> IO [Int]
g n = return [n]
f :: Int -> IO (M.Map String Int)
f n = return (M.fromList [("a", n)])
main :: IO ()
main = do
  r1 <- try (g 3)
  case r1 of
    Left (e :: SomeException) -> putStrLn "err"
    Right v -> print v
  r2 <- try (f 4)
  either (\(e :: SomeException) -> putStrLn "err") (\v -> print v) r2
  r3 <- try $ do
    putStrLn "in"
    return (Just 'x')
  case r3 of
    Left (e :: IOException) -> putStrLn "err"
    Right v -> print v
  r4 <- try (return [True])
  case r4 of
    Right v -> print v
    Left (e :: ArithException) -> putStrLn "err"
