{-# LANGUAGE BangPatterns #-}
module Main where
import Control.Exception
t :: String -> (() -> a) -> IO ()
t n v = do
  r <- try (evaluate (v () `seq` ())) :: IO (Either ErrorCall ())
  putStrLn (n ++ either (const " forced") (const " lazy") r)
main :: IO ()
main = do
  t "pair" (\() -> let (a, b) = error "x" :: (Int, Int) in 'a')
  t "bang pair" (\() -> let !(a, b) = error "x" :: (Int, Int) in 'a')
  t "bang var" (\() -> let !a = error "x" :: Int in 'a')

  t "wild" (\() -> let _ = error "x" in 'a')
  t "just wild" (\() -> let Just _ = (Nothing :: Maybe Int) in 'a')
  t "nested" (\() -> let (a, (b, c)) = (1 :: Int, error "x" :: (Int, Int)) in a)
  t "nested used" (\() -> let (a, (b, c)) = (1 :: Int, error "x" :: (Int, Int)) in b)
  t "two" (\() -> let { (a, b) = error "x" :: (Int, Int); c = 'c' } in c)
  t "two bang" (\() -> let { !(a, b) = error "x" :: (Int, Int); c = 'c' } in c)
  t "bang wild" (\() -> let !_ = error "x" :: Int in 'a')
  t "as" (\() -> let p@(a, b) = error "x" :: (Int, Int) in 'a')
