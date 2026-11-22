{-# LANGUAGE RecordWildCards #-}
-- Unused bindings, each reported by -Wall: the pattern variables `b` and
-- `v`, the local bindings `extra` and `spare`, and the top-level
-- `unusedTop`. Everything else is used, starts with `_`, or is a record
-- field bound by `{..}`.
module Main (main) where

data P = P { px :: Int, py :: Int }

helper :: Int -> Int
helper n = n + 1

unusedTop :: Int
unusedTop = 3

area :: P -> Int
area P{..} = px

firstOf :: Int -> Int -> Int
firstOf a b = a

describe :: Int -> String
describe n = label
  where
    label = "n"
    extra = n * 2

main :: IO ()
main = do
  let k = 1
      spare = 2
  r <- return (helper k)
  _ <- return 0
  case Just r of
    Just v -> print (firstOf r 0, area (P 1 2), describe 1)
    Nothing -> return ()
