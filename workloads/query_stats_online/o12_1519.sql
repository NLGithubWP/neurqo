SELECT COUNT(*) FROM posts as p, tags as t, votes as v WHERE p.Id = t.ExcerptPostId AND p.OwnerUserId = v.UserId AND p.CreationDate>='2014-07-04 00:28:20'::timestamp AND v.BountyAmount<=50;
