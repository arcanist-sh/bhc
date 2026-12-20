{-# LANGUAGE Arrows #-}
module Main where
import Control.Arrow
import qualified Control.Category as Cat
import qualified Data.Map as M
newtype AS s a b = AS { run :: (s, a) -> (s, b) }
instance Cat.Category (AS s) where
  id = AS id
  AS g . AS f = AS (g . f)
instance Arrow (AS s) where
  arr f = AS (\(s, a) -> (s, f a))
  first (AS f) = AS (\(s, (a, c)) -> let (s', b) = f (s, a) in (s', (b, c)))
instance ArrowApply (AS s) where
  app = AS (\(s, (f, b)) -> run f (s, b))
instance ArrowChoice (AS s) where
  left (AS f) = AS (\(s, e) -> case e of { Left l -> let (s', b) = f (s, l) in (s', Left b); Right r -> (s, Right r) })
type St = M.Map Int Int
type R = AS St
getS :: AS s x s
getS = AS (\(s, _) -> (s, s))
modS :: (s -> s) -> AS s x x
modS f = AS (\(s, x) -> (f s, x))
prev :: R Int Int
prev = proc l -> do
  c <- getS -< ()
  returnA -< M.findWithDefault 0 l c
hdr :: R String String
hdr = proc t -> do
  s <- getS -< ()
  let a = t ++ show (M.size s)
  modS (M.insert 9 9) -<< a
main :: IO ()
main = do
  print (run prev (M.fromList [(1, 5)], 1))
  print (run hdr (M.fromList [(1, 5)], "q"))
