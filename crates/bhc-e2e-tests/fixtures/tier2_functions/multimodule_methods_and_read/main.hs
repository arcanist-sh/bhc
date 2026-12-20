module Main where

import qualified Shapes as S
import Shapes (Expr (..), Tagged (..), Wrap (..), render, same, parse)

biggest :: (S.Container t, Ord a) => t a -> a
biggest = S.maximum

main :: IO ()
main = do
  print (Lit 1 :+: Lit (-2) :+: (Lit 3 `Beside` Lit 4))
  print (read "Lit 1 :+: Lit (-2) `Beside` Lit 3" :: Expr)
  print (Tagged { tag = "t", (<+>) = Just 'x' })
  print (read "[Wrap {unWrap = Just 3}, Wrap {unWrap = Nothing}]" :: [Wrap Int])
  print (S.maximum [Just 2, Nothing], S.maximum (S.Two "a" "b"), biggest [[1], [2 :: Int]])
  putStrLn (render ["x", "y"])
  putStrLn (render (S.Two (Just 'a') Nothing))
  print (same ["a"] ["a"], same (S.Two (Just 1) Nothing) (S.Two (Just (2 :: Int)) Nothing))
  print (parse "" "Just 4" :: Maybe Int, parse "" "Lit 5" :: Expr)
