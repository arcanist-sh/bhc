module Main where
import Control.Exception
import qualified Data.Map as M
import qualified Data.IntMap as I
import qualified Data.Set as S
import Data.Maybe
import Data.Either
import Data.Bool
import Data.Function
import Data.Foldable
import Data.List
e :: a
e = error "boom"
t :: Show a => String -> a -> IO ()
t n x = do
  r <- try (evaluate (length (show x)))
  putStrLn (n ++ ": " ++ either (\(ErrorCall m) -> "ERROR " ++ m) (const (show x)) r)
main :: IO ()
main = do
  let m = M.fromList [(1 :: Int, 'a')]; j = Just (3 :: Int); r3 = Right 3 :: Either Int Int
  t "maybe" (maybe (error "x") (+ 1) j)
  t "maybe2" (maybe 0 (error "x") (Nothing :: Maybe Int) :: Int)
  t "either" (either (error "x") (+ 1) r3)
  t "fromMaybe" (fromMaybe (error "x") j)
  t "fromRight" (fromRight (error "x") r3)
  t "fromLeft" (fromLeft (error "x") (Left 4 :: Either Int Int))
  t "bool" (bool (error "x") 'y' True)
  t "bool2" (bool 'n' (error "x") False)
  t "findWithDefault" (M.findWithDefault (error "x") 1 m)
  t "ifindWithDefault" (I.findWithDefault (error "x") 1 (I.fromList [(1, 'q')]))
  t "const" (const 'c' (error "x" :: Int))
  t "foldr" (foldr (\a _ -> a) (error "x") "abc")
  t "foldrM" (M.foldr (\a _ -> a) (error "x") m)
  t "any" (any (> 2) [3, error "x" :: Int])
  t "and" (and [False, error "x"])
  t "or" (True || error "x")
  t "elem" (elem 3 [3, error "x" :: Int])
  t "take" (take 1 ['a', error "x"])
  t "takeWhile" (takeWhile (< 'b') ('a' : 'c' : error "x"))
  t "zip" (zip "" (error "x" :: String))
  t "null" (null [error "x" :: Int])
  t "length" (length [error "x" :: Int])
  t "fst" (fst ('a', error "x" :: Int))
  t "tuple" (case (error "x" :: Int, 'b') of (_, b) -> b)
  t "let" (let y = error "x" :: Int in 'k')
  t "Just" (isJust (Just (error "x" :: Int)))
  t "insertWith" (M.size (M.insertWith (\_ o -> o) 1 (error "x") m))
  t "lookup" (lookup 1 [(1 :: Int, 'a'), (2, error "x")])
  t "seqsnd" (snd (error "x" :: Int, 'b'))
  t "flip" (flip const (error "x" :: Int) 'z')
  t "find" (find (> 1) [2, error "x" :: Int])
  t "mapget" (M.keys (M.fromList [(1 :: Int, error "x" :: Int)]))
  t "on" (((\_ b -> b) `on` id) (error "x") 'q')
  t "zipWith3" (zipWith3 (\a _ _ -> a) "a" [error "x" :: Int] [error "y" :: Int])
  t "foldl" (foldl (\_ b -> b) (error "x") "ab")
  t "foldl'" (foldl (\_ b -> b) 'q' [error "x", 'b'])
  t "listToMaybe" (listToMaybe ['a', error "x"])
  t "head" (fst (fromJust (uncons ('a' : error "x"))))
  t "catMaybes" (take 1 (catMaybes [Just 'a', error "x"]))
