{-# LANGUAGE PatternSynonyms #-}
module Main (main, Shape (.., Square)) where

import Data.List qualified as L
import Data.Map.Strict qualified as M (fromList, size)

data Shape = Rect Int Int

pattern Square :: Int -> Shape
pattern Square n <- Rect n _

main :: IO ()
main = print (L.sort [2, 1 :: Int], M.size (M.fromList [(1 :: Int, 2 :: Int)]))
