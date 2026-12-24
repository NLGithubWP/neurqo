SELECT COUNT(*) FROM posts as p, tags as t, votes as v WHERE p.Id = t.ExcerptPostId AND p.OwnerUserId = v.UserId AND p.CreationDate>='2014-09-09 18:37:00'::timestamp AND p.ViewCount>=77002;
