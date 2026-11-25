-- A class-polymorphic function that only calls another one doing the
-- arithmetic gets its own specialized copy, so the callee is copied at the
-- same type (#187): a polymorphic caller of `md`, and a polymorphic `<>`
-- through a user instance, compute at Double as GHC does.
md :: RealFrac a => a -> a -> a
md n d = n - fromIntegral f * d
  where f = floor (n / d) :: Int

hue :: RealFloat a => a -> a
hue h = h `md` 360

twice :: RealFloat a => a -> a
twice h = hue h + hue (h + 1)

data C a = C a deriving Show

instance (Num a) => Semigroup (C a) where
  C a <> C b = C (a + b)

both :: (Num a) => C a -> C a -> C a
both x y = x <> y

main :: IO ()
main = do
  print (hue (400 :: Double), hue (-90 :: Float))
  print (twice (359 :: Double))
  print (both (C 1.5) (C (2 :: Double)), both (C 1) (C (2 :: Int)))
